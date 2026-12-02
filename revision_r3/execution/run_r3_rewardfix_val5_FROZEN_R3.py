from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import argparse
import json
import math
import platform
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from revision_pipeline.config import (
    HawkesConfig,
    CouplingConfig,
    ScenarioConfig,
    ObjectiveConfig,
    ScalingConfig,
)

from revision_pipeline.data import (
    load_day_data,
    characterize_day,
)

from revision_pipeline.routing import (
    solve_ortools,
    integerization_audit,
)

from revision_pipeline.scenarios import generate_bank

from revision_pipeline.objective import (
    deterministic_stats,
    score,
)

from fair_neighborhoods_fast_FROZEN_R2COMP import (
    propose_distinct_move_fast as propose_distinct_move,
)

from fair_neighborhoods import (
    feasible,
)

# Reuse already-audited corrected stochastic evaluator.
from run_r2a_day1 import (
    evaluate_corrected,
    capacity_utilization,
    save_routes,
    K,
    CAPACITY_SLACK,
)


# ============================================================
# FIXED R2A-V4 PROTOCOL
# ============================================================

DAY = 1
ALPHA = 0.95

N_TRAIN = 100
N_VALIDATION = 100
N_SEARCH = 100
N_TEST = 1000

SEED_TRAIN = 41001
SEED_VALIDATION = 42001
SEED_SEARCH = 43001
SEED_TEST = 44001

# Search-budget matching:
# 1 initial route + 250 evaluated non-null candidates.
SEARCH_EVALUATED_CANDIDATES = 250

SEARCH_SCENARIO_BUDGET = (
    1 + SEARCH_EVALUATED_CANDIDATES
) * N_SEARCH

# RL training pilot.
RL_EPISODES = 20
RL_STEPS = 25

HIDDEN_DIM = 64
LR = 1e-3
GAMMA = 0.99
ENTROPY_BETA = 0.01

# Shared search dynamics.
INITIAL_TEMPERATURE = 5.0
COOLING = 0.995

# Frozen neighborhood specification.
DESTROY_FRAC_MIN = 0.10
DESTROY_FRAC_MAX = 0.15
MAX_DISTINCT_ATTEMPTS = 5

SEED_ALNS_NOMINAL = 51001
SEED_ALNS_MEAN = 52001
SEED_ALNS_CVAR = 53001

SEED_RL_FF = 54001
SEED_RL_GRU = 55001

SEED_RL_SEARCH_FF_MEAN = 56001
SEED_RL_SEARCH_FF_CVAR = 56002
SEED_RL_SEARCH_GRU_MEAN = 56003
SEED_RL_SEARCH_GRU_CVAR = 56004

VALIDATION_ROLLOUT_SEEDS = (
    57001,
    57002,
    57003,
    57004,
    57005,
)


# ============================================================
# Utilities
# ============================================================

def cp(routes):
    return [
        list(map(int, r))
        for r in routes
    ]


def bank_size(bank):
    return len(bank.scenarios)


def sample_q(n_customers, rng):
    frac = float(
        rng.uniform(
            DESTROY_FRAC_MIN,
            DESTROY_FRAC_MAX,
        )
    )

    return max(
        2,
        int(
            math.ceil(
                frac * n_customers
            )
        ),
    )


def risk_eval(
    routes,
    d,
    bank,
    coupling,
):
    return evaluate_corrected(
        routes,
        d,
        bank,
        coupling,
        ALPHA,
    )


def deterministic_value(routes, d):
    st = deterministic_stats(
        routes,
        d,
        K,
        CAPACITY_SLACK,
    )

    return (
        st["distance_km"]
        +
        2.0
        * st["nominal_tardiness_min"]
    )


def state_vector(
    routes,
    d,
    det,
    risk,
    initial_distance,
    tw_scale,
):
    max_w_util, max_v_util = (
        capacity_utilization(
            routes,
            d,
        )
    )

    return np.asarray(
        [
            det["distance_km"]
            / max(initial_distance, 1.0),

            det["nominal_tardiness_min"]
            / tw_scale,

            max_w_util,
            max_v_util,

            risk["tard_mean"]
            / tw_scale,

            risk["tard_std"]
            / tw_scale,

            risk["on_time_mean"],

            risk["omi_exposure_mean"],

            risk["omi_exposure_max"],
        ],
        dtype=np.float32,
    )


def accept_sa(
    current_score,
    candidate_score,
    temperature,
    rng,
):
    delta = (
        candidate_score
        -
        current_score
    )

    if delta <= 0:
        return True

    return (
        rng.random()
        <
        math.exp(
            -delta
            /
            max(
                temperature,
                1e-12,
            )
        )
    )


# ============================================================
# Policies
# ============================================================

class FFPolicy(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(9, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, 3),
        )

    def forward(self, x):
        return self.net(x)


class GRUPolicy(nn.Module):

    def __init__(self):
        super().__init__()

        self.gru = nn.GRU(
            input_size=9,
            hidden_size=HIDDEN_DIM,
            batch_first=True,
        )

        self.head = nn.Linear(
            HIDDEN_DIM,
            3,
        )

    def forward(self, x, h=None):
        y, h2 = self.gru(x, h)

        logits = self.head(
            y[:, -1, :]
        )

        return logits, h2


def policy_step(
    policy,
    policy_type,
    state,
    hidden,
):
    x = torch.tensor(
        state,
        dtype=torch.float32,
    )

    if policy_type == "ff":
        logits = policy(
            x.view(1, -1)
        )
        hidden2 = None
    else:
        logits, hidden2 = policy(
            x.view(1, 1, -1),
            hidden,
        )

    dist = (
        torch.distributions
        .Categorical(
            logits=logits
        )
    )

    action_tensor = dist.sample()

    return (
        int(action_tensor.item()),
        dist.log_prob(
            action_tensor
        ).squeeze(),
        dist.entropy().squeeze(),
        hidden2,
    )


# ============================================================
# Adaptive ALNS
# ============================================================

def update_weights(
    weights,
    uses,
    rewards,
):
    for j in range(3):
        if uses[j] > 0:
            observed = (
                rewards[j]
                /
                uses[j]
            )

            weights[j] = (
                0.8 * weights[j]
                +
                0.2
                * max(
                    observed,
                    1e-6,
                )
            )

    uses[:] = 0
    rewards[:] = 0


def run_alns_stochastic(
    d,
    initial,
    bank,
    coupling,
    objective,
    seed,
):
    rng = np.random.default_rng(seed)

    weights = np.ones(
        3,
        dtype=float,
    )

    uses = np.zeros(
        3,
        dtype=float,
    )

    rewards = np.zeros(
        3,
        dtype=float,
    )

    current = cp(initial)

    current_det = deterministic_stats(
        current,
        d,
        K,
        CAPACITY_SLACK,
    )

    current_risk = risk_eval(
        current,
        d,
        bank,
        coupling,
    )

    scenario_evals = bank_size(bank)

    current_score = score(
        current_det,
        current_risk,
        objective,
    )

    best = cp(current)
    best_score = float(current_score)

    evaluated = 0
    decisions = 0
    nulls = 0

    temperature = (
        INITIAL_TEMPERATURE
    )

    rows = []

    start = time.perf_counter()

    while (
        evaluated
        <
        SEARCH_EVALUATED_CANDIDATES
    ):
        decisions += 1

        probabilities = (
            weights
            /
            weights.sum()
        )

        operator = int(
            rng.choice(
                3,
                p=probabilities,
            )
        )

        q = sample_q(
            len(d.orders),
            rng,
        )

        candidate = (
            propose_distinct_move(
                current,
                d,
                operator,
                q,
                rng,
                K=K,
                slack=CAPACITY_SLACK,
                max_attempts=
                    MAX_DISTINCT_ATTEMPTS,
            )
        )

        uses[operator] += 1

        if candidate == current:
            nulls += 1

            rows.append({
                "decision":
                    decisions,

                "evaluated":
                    evaluated,

                "operator":
                    operator,

                "q":
                    q,

                "null":
                    1,

                "accepted":
                    0,

                "current_score":
                    current_score,

                "best_score":
                    best_score,
            })

            if decisions % 25 == 0:
                update_weights(
                    weights,
                    uses,
                    rewards,
                )

            continue

        candidate_det = deterministic_stats(
            candidate,
            d,
            K,
            CAPACITY_SLACK,
        )

        candidate_risk = risk_eval(
            candidate,
            d,
            bank,
            coupling,
        )

        scenario_evals += (
            bank_size(bank)
        )

        evaluated += 1

        candidate_score = score(
            candidate_det,
            candidate_risk,
            objective,
        )

        accepted = accept_sa(
            current_score,
            candidate_score,
            temperature,
            rng,
        )

        award = 0.0

        if candidate_score < best_score:
            best = cp(candidate)
            best_score = float(
                candidate_score
            )
            award = 8.0

        elif (
            candidate_score
            <
            current_score
        ):
            award = 4.0

        elif accepted:
            award = 1.0

        rewards[operator] += award

        if accepted:
            current = candidate
            current_det = candidate_det
            current_risk = candidate_risk
            current_score = float(
                candidate_score
            )

        rows.append({
            "decision":
                decisions,

            "evaluated":
                evaluated,

            "operator":
                operator,

            "q":
                q,

            "null":
                0,

            "accepted":
                int(accepted),

            "candidate_score":
                float(candidate_score),

            "current_score":
                float(current_score),

            "best_score":
                float(best_score),

            "w_random":
                float(weights[0]),

            "w_worst":
                float(weights[1]),

            "w_shaw":
                float(weights[2]),
        })

        temperature *= COOLING

        if decisions % 25 == 0:
            update_weights(
                weights,
                uses,
                rewards,
            )

    runtime = (
        time.perf_counter()
        -
        start
    )

    return {
        "routes":
            best,

        "best_score":
            best_score,

        "scenario_evals":
            scenario_evals,

        "evaluated_candidates":
            evaluated,

        "operator_decisions":
            decisions,

        "null_proposals":
            nulls,

        "runtime_s":
            runtime,

        "log":
            pd.DataFrame(rows),
    }


def run_alns_nominal(
    d,
    initial,
    seed,
):
    rng = np.random.default_rng(seed)

    weights = np.ones(3)
    uses = np.zeros(3)
    rewards = np.zeros(3)

    current = cp(initial)

    current_score = (
        deterministic_value(
            current,
            d,
        )
    )

    best = cp(current)
    best_score = current_score

    evaluated = 0
    decisions = 0
    nulls = 0

    temperature = (
        INITIAL_TEMPERATURE
    )

    rows = []

    start = time.perf_counter()

    while (
        evaluated
        <
        SEARCH_EVALUATED_CANDIDATES
    ):
        decisions += 1

        probabilities = (
            weights
            /
            weights.sum()
        )

        operator = int(
            rng.choice(
                3,
                p=probabilities,
            )
        )

        q = sample_q(
            len(d.orders),
            rng,
        )

        candidate = (
            propose_distinct_move(
                current,
                d,
                operator,
                q,
                rng,
                K=K,
                slack=CAPACITY_SLACK,
                max_attempts=
                    MAX_DISTINCT_ATTEMPTS,
            )
        )

        uses[operator] += 1

        if candidate == current:
            nulls += 1

            if decisions % 25 == 0:
                update_weights(
                    weights,
                    uses,
                    rewards,
                )

            continue

        evaluated += 1

        candidate_score = (
            deterministic_value(
                candidate,
                d,
            )
        )

        accepted = accept_sa(
            current_score,
            candidate_score,
            temperature,
            rng,
        )

        award = 0.0

        if candidate_score < best_score:
            best = cp(candidate)
            best_score = float(
                candidate_score
            )
            award = 8.0

        elif (
            candidate_score
            <
            current_score
        ):
            award = 4.0

        elif accepted:
            award = 1.0

        rewards[operator] += award

        if accepted:
            current = candidate
            current_score = float(
                candidate_score
            )

        rows.append({
            "decision":
                decisions,

            "evaluated":
                evaluated,

            "operator":
                operator,

            "q":
                q,

            "accepted":
                int(accepted),

            "candidate_score":
                float(candidate_score),

            "current_score":
                float(current_score),

            "best_score":
                float(best_score),
        })

        temperature *= COOLING

        if decisions % 25 == 0:
            update_weights(
                weights,
                uses,
                rewards,
            )

    runtime = (
        time.perf_counter()
        -
        start
    )

    return {
        "routes":
            best,

        "best_score":
            float(best_score),

        "scenario_evals":
            0,

        "evaluated_candidates":
            evaluated,

        "operator_decisions":
            decisions,

        "null_proposals":
            nulls,

        "runtime_s":
            runtime,

        "log":
            pd.DataFrame(rows),
    }


# ============================================================
# Policy validation
# ============================================================

def validate_policy(
    policy,
    policy_type,
    d,
    initial,
    bank,
    coupling,
    objective,
    initial_distance,
    tw_scale,
    seed,
):
    policy.eval()

    scenario_evals = 0
    nulls = 0

    with torch.random.fork_rng():
        torch.manual_seed(seed)

        rng = np.random.default_rng(
            seed
        )

        current = cp(initial)

        current_det = deterministic_stats(
            current,
            d,
            K,
            CAPACITY_SLACK,
        )

        current_risk = risk_eval(
            current,
            d,
            bank,
            coupling,
        )

        scenario_evals += (
            bank_size(bank)
        )

        current_score = score(
            current_det,
            current_risk,
            objective,
        )

        best_score = float(
            current_score
        )

        hidden = None

        temperature = (
            INITIAL_TEMPERATURE
        )

        with torch.no_grad():
            for _ in range(RL_STEPS):

                state = state_vector(
                    current,
                    d,
                    current_det,
                    current_risk,
                    initial_distance,
                    tw_scale,
                )

                (
                    operator,
                    _,
                    _,
                    hidden,
                ) = policy_step(
                    policy,
                    policy_type,
                    state,
                    hidden,
                )

                q = sample_q(
                    len(d.orders),
                    rng,
                )

                candidate = (
                    propose_distinct_move(
                        current,
                        d,
                        operator,
                        q,
                        rng,
                        K=K,
                        slack=
                            CAPACITY_SLACK,
                        max_attempts=
                            MAX_DISTINCT_ATTEMPTS,
                    )
                )

                if candidate == current:
                    nulls += 1
                    continue

                candidate_det = (
                    deterministic_stats(
                        candidate,
                        d,
                        K,
                        CAPACITY_SLACK,
                    )
                )

                candidate_risk = (
                    risk_eval(
                        candidate,
                        d,
                        bank,
                        coupling,
                    )
                )

                scenario_evals += (
                    bank_size(bank)
                )

                candidate_score = score(
                    candidate_det,
                    candidate_risk,
                    objective,
                )

                best_score = min(
                    best_score,
                    float(
                        candidate_score
                    ),
                )

                accepted = accept_sa(
                    current_score,
                    candidate_score,
                    temperature,
                    rng,
                )

                if accepted:
                    current = candidate
                    current_det = (
                        candidate_det
                    )
                    current_risk = (
                        candidate_risk
                    )
                    current_score = float(
                        candidate_score
                    )

                temperature *= COOLING

    return (
        float(best_score),
        scenario_evals,
        nulls,
    )


# ============================================================
# RL training
# ============================================================

def train_policy(
    policy_type,
    risk_mode,
    d,
    initial,
    train_bank,
    validation_bank,
    coupling,
    seed,
):
    np.random.seed(seed)
    torch.manual_seed(seed)

    rng = np.random.default_rng(seed)

    if policy_type == "ff":
        policy = FFPolicy()
    else:
        policy = GRUPolicy()

    optimizer = torch.optim.Adam(
        policy.parameters(),
        lr=LR,
    )

    objective = ObjectiveConfig(
        risk_mode=risk_mode,
        alpha=ALPHA,
    )

    initial_det = deterministic_stats(
        initial,
        d,
        K,
        CAPACITY_SLACK,
    )

    initial_distance = float(
        initial_det["distance_km"]
    )

    tw_scale = max(
        float(
            (
                d.orders.lat_min
                -
                d.orders.eat_min
            ).mean()
        ),
        1.0,
    )

    best_validation = np.inf

    best_state = deepcopy(
        policy.state_dict()
    )

    total_train_evals = 0
    total_validation_evals = 0
    total_nulls = 0

    log_rows = []

    start = time.perf_counter()

    for episode in range(
        1,
        RL_EPISODES + 1,
    ):
        policy.train()

        routes = cp(initial)

        det = deterministic_stats(
            routes,
            d,
            K,
            CAPACITY_SLACK,
        )

        risk = risk_eval(
            routes,
            d,
            train_bank,
            coupling,
        )

        total_train_evals += (
            bank_size(train_bank)
        )

        current_score = score(
            det,
            risk,
            objective,
        )

        hidden = None

        log_probs = []
        entropies = []
        rewards = []

        episode_nulls = 0

        temperature = (
            INITIAL_TEMPERATURE
        )

        for _ in range(RL_STEPS):

            state = state_vector(
                routes,
                d,
                det,
                risk,
                initial_distance,
                tw_scale,
            )

            (
                operator,
                log_prob,
                entropy,
                hidden,
            ) = policy_step(
                policy,
                policy_type,
                state,
                hidden,
            )

            q = sample_q(
                len(d.orders),
                rng,
            )

            candidate = (
                propose_distinct_move(
                    routes,
                    d,
                    operator,
                    q,
                    rng,
                    K=K,
                    slack=
                        CAPACITY_SLACK,
                    max_attempts=
                        MAX_DISTINCT_ATTEMPTS,
                )
            )

            log_probs.append(
                log_prob
            )

            entropies.append(
                entropy
            )

            if candidate == routes:
                rewards.append(0.0)
                episode_nulls += 1
                total_nulls += 1
                continue

            candidate_det = (
                deterministic_stats(
                    candidate,
                    d,
                    K,
                    CAPACITY_SLACK,
                )
            )

            candidate_risk = risk_eval(
                candidate,
                d,
                train_bank,
                coupling,
            )

            total_train_evals += (
                bank_size(
                    train_bank
                )
            )

            candidate_score = score(
                candidate_det,
                candidate_risk,
                objective,
            )

            accepted = accept_sa(
                current_score,
                candidate_score,
                temperature,
                rng,
            )

            # ------------------------------------------------
            # Frozen RL reward specification:
            #
            # Reward measures the quality of the candidate
            # generated by the selected operator, evaluated on
            # exactly the same scenario bank as the current
            # solution.
            #
            # SA acceptance controls the state transition only.
            # A rejected poor candidate therefore retains a
            # negative learning signal instead of being mapped
            # to reward zero.
            # ------------------------------------------------

            reward = (
                float(current_score)
                -
                float(candidate_score)
            )

            rewards.append(
                reward
            )

            if accepted:
                routes = candidate
                det = candidate_det
                risk = candidate_risk
                current_score = float(
                    candidate_score
                )

            temperature *= COOLING

        # Discounted returns.
        G = 0.0
        returns = []

        for r in rewards[::-1]:
            G = r + GAMMA * G
            returns.append(G)

        returns = torch.tensor(
            returns[::-1],
            dtype=torch.float32,
        )

        if (
            len(returns) > 1
            and
            float(
                returns.std()
            ) > 1e-12
        ):
            returns = (
                returns
                -
                returns.mean()
            ) / (
                returns.std()
                +
                1e-8
            )

        lp = torch.stack(
            log_probs
        )

        en = torch.stack(
            entropies
        )

        policy_loss = -(
            lp * returns
        ).sum()

        entropy_bonus = (
            en.sum()
        )

        loss = (
            policy_loss
            -
            ENTROPY_BETA
            * entropy_bonus
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # ----------------------------------------------------
        # Robust CRN checkpoint validation.
        #
        # Every checkpoint is evaluated using the same five
        # fixed rollout seeds. The validation ScenarioBank is
        # unchanged. Checkpoint selection uses the mean best
        # objective over the five stochastic rollouts.
        # ----------------------------------------------------

        validation_scores = []
        val_evals = 0
        val_nulls = 0

        for validation_seed in VALIDATION_ROLLOUT_SEEDS:

            (
                rollout_score,
                rollout_evals,
                rollout_nulls,
            ) = validate_policy(
                policy,
                policy_type,
                d,
                initial,
                validation_bank,
                coupling,
                objective,
                initial_distance,
                tw_scale,
                validation_seed,
            )

            validation_scores.append(
                float(rollout_score)
            )

            val_evals += int(
                rollout_evals
            )

            val_nulls += int(
                rollout_nulls
            )

        val_score = float(
            np.mean(validation_scores)
        )

        val_score_std = float(
            np.std(
                validation_scores,
                ddof=1,
            )
        )

        total_validation_evals += (
            val_evals
        )

        if val_score < best_validation:
            best_validation = val_score
            best_state = deepcopy(
                policy.state_dict()
            )

        log_rows.append({
            "episode":
                episode,

            "loss":
                float(
                    loss.detach()
                ),

            "policy_loss":
                float(
                    policy_loss.detach()
                ),

            "entropy_mean":
                float(
                    en.mean().detach()
                ),

            "episode_reward_sum":
                float(
                    sum(rewards)
                ),

            "episode_nulls":
                episode_nulls,

            "validation_score":
                val_score,

            "validation_score_std":
                val_score_std,
            "validation_rollouts":
                len(
                    VALIDATION_ROLLOUT_SEEDS
                ),
            "best_validation_score":
                float(
                    best_validation
                ),

            "validation_nulls":
                val_nulls,

            "cumulative_train_scenario_evals":
                total_train_evals,

            "cumulative_validation_scenario_evals":
                total_validation_evals,
        })

    runtime = (
        time.perf_counter()
        -
        start
    )

    policy.load_state_dict(
        best_state
    )

    policy.eval()

    return {
        "policy":
            policy,

        "best_validation_score":
            float(
                best_validation
            ),

        "train_scenario_evals":
            total_train_evals,

        "validation_scenario_evals":
            total_validation_evals,

        "training_null_decisions":
            total_nulls,

        "runtime_s":
            runtime,

        "log":
            pd.DataFrame(
                log_rows
            ),

        "initial_distance":
            initial_distance,

        "tw_scale":
            tw_scale,
    }


# ============================================================
# Frozen policy-guided search
# ============================================================

def run_policy_search(
    policy,
    policy_type,
    risk_mode,
    d,
    initial,
    search_bank,
    coupling,
    initial_distance,
    tw_scale,
    seed,
):
    objective = ObjectiveConfig(
        risk_mode=risk_mode,
        alpha=ALPHA,
    )

    rng = np.random.default_rng(seed)

    current = cp(initial)

    current_det = deterministic_stats(
        current,
        d,
        K,
        CAPACITY_SLACK,
    )

    current_risk = risk_eval(
        current,
        d,
        search_bank,
        coupling,
    )

    scenario_evals = (
        bank_size(search_bank)
    )

    current_score = score(
        current_det,
        current_risk,
        objective,
    )

    best = cp(current)
    best_score = float(
        current_score
    )

    evaluated = 0
    decisions = 0
    nulls = 0

    temperature = (
        INITIAL_TEMPERATURE
    )

    hidden = None

    rows = []

    start = time.perf_counter()

    policy.eval()

    with torch.random.fork_rng():
        torch.manual_seed(seed)

        with torch.no_grad():

            while (
                evaluated
                <
                SEARCH_EVALUATED_CANDIDATES
            ):
                decisions += 1

                state = state_vector(
                    current,
                    d,
                    current_det,
                    current_risk,
                    initial_distance,
                    tw_scale,
                )

                (
                    operator,
                    _,
                    _,
                    hidden,
                ) = policy_step(
                    policy,
                    policy_type,
                    state,
                    hidden,
                )

                q = sample_q(
                    len(d.orders),
                    rng,
                )

                candidate = (
                    propose_distinct_move(
                        current,
                        d,
                        operator,
                        q,
                        rng,
                        K=K,
                        slack=
                            CAPACITY_SLACK,
                        max_attempts=
                            MAX_DISTINCT_ATTEMPTS,
                    )
                )

                if candidate == current:
                    nulls += 1

                    rows.append({
                        "decision":
                            decisions,

                        "evaluated":
                            evaluated,

                        "operator":
                            operator,

                        "q":
                            q,

                        "null":
                            1,

                        "accepted":
                            0,

                        "current_score":
                            current_score,

                        "best_score":
                            best_score,
                    })

                    continue

                candidate_det = (
                    deterministic_stats(
                        candidate,
                        d,
                        K,
                        CAPACITY_SLACK,
                    )
                )

                candidate_risk = risk_eval(
                    candidate,
                    d,
                    search_bank,
                    coupling,
                )

                scenario_evals += (
                    bank_size(
                        search_bank
                    )
                )

                evaluated += 1

                candidate_score = score(
                    candidate_det,
                    candidate_risk,
                    objective,
                )

                accepted = accept_sa(
                    current_score,
                    candidate_score,
                    temperature,
                    rng,
                )

                if candidate_score < best_score:
                    best = cp(candidate)
                    best_score = float(
                        candidate_score
                    )

                if accepted:
                    current = candidate
                    current_det = (
                        candidate_det
                    )
                    current_risk = (
                        candidate_risk
                    )
                    current_score = float(
                        candidate_score
                    )

                rows.append({
                    "decision":
                        decisions,

                    "evaluated":
                        evaluated,

                    "operator":
                        operator,

                    "q":
                        q,

                    "null":
                        0,

                    "accepted":
                        int(accepted),

                    "candidate_score":
                        float(
                            candidate_score
                        ),

                    "current_score":
                        float(
                            current_score
                        ),

                    "best_score":
                        float(
                            best_score
                        ),
                })

                temperature *= COOLING

    runtime = (
        time.perf_counter()
        -
        start
    )

    return {
        "routes":
            best,

        "best_score":
            best_score,

        "scenario_evals":
            scenario_evals,

        "evaluated_candidates":
            evaluated,

        "operator_decisions":
            decisions,

        "null_proposals":
            nulls,

        "runtime_s":
            runtime,

        "log":
            pd.DataFrame(rows),
    }


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        required=True,
    )

    parser.add_argument(
        "--out",
        default="R2A_V5_OUTPUT",
    )

    args = parser.parse_args()

    out = Path(args.out)

    for sub in [
        "routes",
        "logs",
        "models",
        "metadata",
        "paired",
    ]:
        (
            out / sub
        ).mkdir(
            parents=True,
            exist_ok=True,
        )

    d = load_day_data(
        args.data_root,
        DAY,
    )

    scaling = ScalingConfig()

    horizon = float(
        d.orders.lat_min.max()
        + 60
    )

    hawkes = HawkesConfig(
        mu=0.01,
        beta=0.60,
        eta=0.35,
        horizon_min=horizon,
    )

    coupling = CouplingConfig(
        kappa=0.90,
    )

    scenario_cfg = ScenarioConfig(
        method="pert",
        pert_lambda=4.0,
    )

    print(
        "\nGenerating four "
        "independent scenario banks..."
    )

    bank_start = time.perf_counter()

    train_bank = generate_bank(
        d,
        hawkes,
        scenario_cfg,
        N_TRAIN,
        SEED_TRAIN,
    )

    validation_bank = generate_bank(
        d,
        hawkes,
        scenario_cfg,
        N_VALIDATION,
        SEED_VALIDATION,
    )

    search_bank = generate_bank(
        d,
        hawkes,
        scenario_cfg,
        N_SEARCH,
        SEED_SEARCH,
    )

    test_bank = generate_bank(
        d,
        hawkes,
        scenario_cfg,
        N_TEST,
        SEED_TEST,
    )

    bank_runtime = (
        time.perf_counter()
        -
        bank_start
    )

    print(
        "Loading frozen V5 OR-Tools "
        "initial solution..."
    )

    # --------------------------------------------------------
    # R3 FAST-SMOKE:
    # freeze the exact V5 OR-Tools initial solution.
    #
    # This removes solver wall-clock variability from the
    # equivalence experiment. No OR-Tools optimization is
    # performed in this smoke run.
    # --------------------------------------------------------

    frozen_v5_root = Path(
        "R2A_V5_OUTPUT"
    )

    frozen_route_file = (
        frozen_v5_root
        /
        "routes"
        /
        "OR-Tools.json"
    )

    frozen_report_file = (
        frozen_v5_root
        /
        "R2A_V5_REPORT.json"
    )

    if not frozen_route_file.exists():
        raise FileNotFoundError(
            frozen_route_file
        )

    if not frozen_report_file.exists():
        raise FileNotFoundError(
            frozen_report_file
        )

    initial = json.loads(
        frozen_route_file.read_text()
    )

    frozen_v5_report = json.loads(
        frozen_report_file.read_text()
    )

    ort_stats = (
        frozen_v5_report["ortools"]
    )

    # Deliberately zero in this equivalence smoke because
    # OR-Tools is not executed.
    ort_runtime = 0.0

    if not feasible(
        initial,
        d,
        K,
        CAPACITY_SLACK,
    ):
        raise RuntimeError(
            "OR-Tools initial route "
            "is infeasible."
        )

    save_routes(
        out
        /
        "routes"
        /
        "OR-Tools.json",
        initial,
    )

    methods = {
        "OR-Tools":
            cp(initial),
    }

    search_info = {
        "OR-Tools": {
            "runtime_s":
                ort_runtime,

            "scenario_evals":
                0,

            "evaluated_candidates":
                0,

            "operator_decisions":
                0,

            "null_proposals":
                0,
        }
    }

    training_info = {
        "OR-Tools": {
            "runtime_s": 0,
            "train_scenario_evals": 0,
            "validation_scenario_evals": 0,
        }
    }

    # --------------------------------------------------------
    # Nominal ALNS
    # --------------------------------------------------------

    print("Running ALNS-Nominal...")

    nominal = run_alns_nominal(
        d,
        initial,
        SEED_ALNS_NOMINAL,
    )

    methods[
        "ALNS-Nominal"
    ] = nominal["routes"]

    search_info[
        "ALNS-Nominal"
    ] = nominal

    training_info[
        "ALNS-Nominal"
    ] = {
        "runtime_s": 0,
        "train_scenario_evals": 0,
        "validation_scenario_evals": 0,
    }

    nominal["log"].to_csv(
        out
        /
        "logs"
        /
        "ALNS-Nominal.csv",
        index=False,
    )

    save_routes(
        out
        /
        "routes"
        /
        "ALNS-Nominal.json",
        nominal["routes"],
    )

    # --------------------------------------------------------
    # Stochastic ALNS
    # --------------------------------------------------------

    for (
        name,
        mode,
        seed,
    ) in [
        (
            "ALNS-Mean",
            "mean",
            SEED_ALNS_MEAN,
        ),
        (
            "ALNS-CVaR",
            "cvar",
            SEED_ALNS_CVAR,
        ),
    ]:
        print(f"Running {name}...")

        objective = ObjectiveConfig(
            risk_mode=mode,
            alpha=ALPHA,
        )

        result = run_alns_stochastic(
            d,
            initial,
            search_bank,
            coupling,
            objective,
            seed,
        )

        methods[name] = (
            result["routes"]
        )

        search_info[name] = result

        training_info[name] = {
            "runtime_s": 0,
            "train_scenario_evals": 0,
            "validation_scenario_evals": 0,
        }

        result["log"].to_csv(
            out
            /
            "logs"
            /
            f"{name}.csv",
            index=False,
        )

        save_routes(
            out
            /
            "routes"
            /
            f"{name}.json",
            result["routes"],
        )

    # --------------------------------------------------------
    # RL training + frozen policy search
    # --------------------------------------------------------

    rl_specs = [
        (
            "RL-FF-Mean",
            "ff",
            "mean",
            SEED_RL_FF,
            SEED_RL_SEARCH_FF_MEAN,
        ),
        (
            "RL-FF-CVaR",
            "ff",
            "cvar",
            SEED_RL_FF,
            SEED_RL_SEARCH_FF_CVAR,
        ),
        (
            "RL-GRU-Mean",
            "gru",
            "mean",
            SEED_RL_GRU,
            SEED_RL_SEARCH_GRU_MEAN,
        ),
        (
            "RL-GRU-CVaR",
            "gru",
            "cvar",
            SEED_RL_GRU,
            SEED_RL_SEARCH_GRU_CVAR,
        ),
    ]

    for (
        name,
        policy_type,
        risk_mode,
        training_seed,
        search_seed,
    ) in rl_specs:

        print(
            f"Training {name}..."
        )

        trained = train_policy(
            policy_type,
            risk_mode,
            d,
            initial,
            train_bank,
            validation_bank,
            coupling,
            training_seed,
        )

        trained["log"].to_csv(
            out
            /
            "logs"
            /
            f"{name}_training.csv",
            index=False,
        )

        torch.save(
            trained[
                "policy"
            ].state_dict(),
            out
            /
            "models"
            /
            f"{name}.pt",
        )

        training_info[name] = {
            "runtime_s":
                trained["runtime_s"],

            "train_scenario_evals":
                trained[
                    "train_scenario_evals"
                ],

            "validation_scenario_evals":
                trained[
                    "validation_scenario_evals"
                ],

            "best_validation_score":
                trained[
                    "best_validation_score"
                ],

            "training_null_decisions":
                trained[
                    "training_null_decisions"
                ],
        }

        print(
            f"Frozen-policy search "
            f"{name}..."
        )

        searched = run_policy_search(
            trained["policy"],
            policy_type,
            risk_mode,
            d,
            initial,
            search_bank,
            coupling,
            trained[
                "initial_distance"
            ],
            trained[
                "tw_scale"
            ],
            search_seed,
        )

        methods[name] = (
            searched["routes"]
        )

        search_info[name] = searched

        searched["log"].to_csv(
            out
            /
            "logs"
            /
            f"{name}_search.csv",
            index=False,
        )

        save_routes(
            out
            /
            "routes"
            /
            f"{name}.json",
            searched["routes"],
        )

    # --------------------------------------------------------
    # HARD SEARCH-BUDGET FAIRNESS GATE
    # --------------------------------------------------------

    stochastic_methods = [
        "ALNS-Mean",
        "ALNS-CVaR",
        "RL-FF-Mean",
        "RL-FF-CVaR",
        "RL-GRU-Mean",
        "RL-GRU-CVaR",
    ]

    for name in stochastic_methods:
        got = search_info[
            name
        ]["scenario_evals"]

        if got != SEARCH_SCENARIO_BUDGET:
            raise RuntimeError(
                f"SEARCH BUDGET FAIL "
                f"{name}: "
                f"{got} != "
                f"{SEARCH_SCENARIO_BUDGET}"
            )

    print(
        "\nSearch-budget gate: PASS"
    )

    # --------------------------------------------------------
    # Independent common test
    # --------------------------------------------------------

    print(
        "Evaluating all methods "
        "on independent common "
        "test bank..."
    )

    summary_rows = []
    paired_rows = []

    for name, routes in methods.items():

        if not feasible(
            routes,
            d,
            K,
            CAPACITY_SLACK,
        ):
            raise RuntimeError(
                f"Final capacity failure: "
                f"{name}"
            )

        det = deterministic_stats(
            routes,
            d,
            K,
            CAPACITY_SLACK,
        )

        t0 = time.perf_counter()

        risk = risk_eval(
            routes,
            d,
            test_bank,
            coupling,
        )

        test_runtime = (
            time.perf_counter()
            -
            t0
        )

        obj_mean = ObjectiveConfig(
            risk_mode="mean",
            alpha=ALPHA,
        )

        obj_cvar = ObjectiveConfig(
            risk_mode="cvar",
            alpha=ALPHA,
        )

        sinfo = search_info[name]

        tinfo = training_info[name]

        summary_rows.append({
            "method":
                name,

            "distance_km":
                det["distance_km"],

            "nominal_tardiness_min":
                det[
                    "nominal_tardiness_min"
                ],

            "over_weight_kg":
                det["over_weight_kg"],

            "over_volume_m3":
                det["over_volume_m3"],

            "tard_mean":
                risk["tard_mean"],

            "tard_std":
                risk["tard_std"],

            "tard_var95":
                risk["tard_var"],

            "tard_cvar95":
                risk["tard_cvar"],

            "on_time_mean":
                risk["on_time_mean"],

            "max_tard_mean":
                risk[
                    "max_tard_mean"
                ],

            "omi_exposure_mean":
                risk[
                    "omi_exposure_mean"
                ],

            "omi_exposure_max":
                risk[
                    "omi_exposure_max"
                ],

            "J_mean_test":
                score(
                    det,
                    risk,
                    obj_mean,
                ),

            "J_cvar_test":
                score(
                    det,
                    risk,
                    obj_cvar,
                ),

            "training_runtime_s":
                tinfo[
                    "runtime_s"
                ],

            "search_runtime_s":
                sinfo[
                    "runtime_s"
                ],

            "test_runtime_s":
                test_runtime,

            "training_scenario_evals":
                tinfo[
                    "train_scenario_evals"
                ],

            "validation_scenario_evals":
                tinfo[
                    "validation_scenario_evals"
                ],

            "search_scenario_evals":
                sinfo[
                    "scenario_evals"
                ],

            "search_evaluated_candidates":
                sinfo[
                    "evaluated_candidates"
                ],

            "search_operator_decisions":
                sinfo[
                    "operator_decisions"
                ],

            "search_null_proposals":
                sinfo[
                    "null_proposals"
                ],
        })

        for sid, tard in enumerate(
            risk[
                "per_scenario_tardiness"
            ]
        ):
            paired_rows.append({
                "scenario_id":
                    sid,

                "method":
                    name,

                "tardiness":
                    float(tard),
            })

    summary = pd.DataFrame(
        summary_rows
    )

    summary = summary.sort_values(
        [
            "tard_cvar95",
            "tard_mean",
        ]
    )

    summary.to_csv(
        out / "summary.csv",
        index=False,
    )

    paired = pd.DataFrame(
        paired_rows
    )

    paired.to_csv(
        out
        /
        "paired"
        /
        "per_scenario_tardiness.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Paired descriptive comparisons
    # --------------------------------------------------------

    wide = paired.pivot(
        index="scenario_id",
        columns="method",
        values="tardiness",
    )

    comparisons = []

    for reference in [
        "OR-Tools",
        "ALNS-CVaR",
        "ALNS-Mean",
    ]:
        for name in wide.columns:

            if name == reference:
                continue

            delta = (
                wide[name]
                -
                wide[reference]
            )

            comparisons.append({
                "method":
                    name,

                "reference":
                    reference,

                "mean_delta_tardiness":
                    float(
                        delta.mean()
                    ),

                "median_delta_tardiness":
                    float(
                        delta.median()
                    ),

                "fraction_lower":
                    float(
                        (
                            delta < 0
                        ).mean()
                    ),

                "fraction_equal":
                    float(
                        (
                            np.abs(delta)
                            < 1e-12
                        ).mean()
                    ),
            })

    pd.DataFrame(
        comparisons
    ).to_csv(
        out
        /
        "paired"
        /
        "paired_comparisons.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Budget audit
    # --------------------------------------------------------

    budget_rows = []

    for name in methods:

        s = search_info[name]
        t = training_info[name]

        budget_rows.append({
            "method":
                name,

            "training_scenario_evals":
                t[
                    "train_scenario_evals"
                ],

            "validation_scenario_evals":
                t[
                    "validation_scenario_evals"
                ],

            "search_scenario_evals":
                s[
                    "scenario_evals"
                ],

            "search_evaluated_candidates":
                s[
                    "evaluated_candidates"
                ],

            "search_operator_decisions":
                s[
                    "operator_decisions"
                ],

            "search_null_proposals":
                s[
                    "null_proposals"
                ],

            "training_runtime_s":
                t["runtime_s"],

            "search_runtime_s":
                s["runtime_s"],
        })

    pd.DataFrame(
        budget_rows
    ).to_csv(
        out
        /
        "budget_audit.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    bank_meta = {
        "train": {
            "n": N_TRAIN,
            "seed": SEED_TRAIN,
        },
        "validation": {
            "n": N_VALIDATION,
            "seed": SEED_VALIDATION,
        },
        "search": {
            "n": N_SEARCH,
            "seed": SEED_SEARCH,
        },
        "test": {
            "n": N_TEST,
            "seed": SEED_TEST,
        },
    }

    (
        out
        /
        "metadata"
        /
        "scenario_banks.json"
    ).write_text(
        json.dumps(
            bank_meta,
            indent=2,
        )
    )

    report = {
        "stage":
            "R2A-V4 Day-1 "
            "Fairness Pilot",

        "status":
            "PASS",

        "warning":
            "Pilot only; not final "
            "manuscript evidence.",

        "machine":
            platform.machine(),

        "python":
            platform.python_version(),

        "torch":
            torch.__version__,

        "device":
            "cpu",

        "day":
            characterize_day(d),

        "integerization":
            integerization_audit(
                d,
                scaling,
                K,
                CAPACITY_SLACK,
            ),

        "hawkes":
            hawkes.__dict__,

        "coupling":
            coupling.__dict__,

        "scenario_banks":
            bank_meta,

        "bank_generation_runtime_s":
            bank_runtime,

        "neighborhood": {
            "destroy_fraction_min":
                DESTROY_FRAC_MIN,

            "destroy_fraction_max":
                DESTROY_FRAC_MAX,

            "max_distinct_attempts":
                MAX_DISTINCT_ATTEMPTS,

            "status":
                "FROZEN BEFORE V4 "
                "method comparison",
        },

        "rl": {
            "episodes":
                RL_EPISODES,

            "steps_per_episode":
                RL_STEPS,

            "hidden_dim":
                HIDDEN_DIM,

            "learning_rate":
                LR,

            "gamma":
                GAMMA,

            "entropy_beta":
                ENTROPY_BETA,

            "training_and_search":
                "separated",

            "frozen_policy_search":
                True,
        },

        "search_fairness": {
            "evaluated_candidates":
                SEARCH_EVALUATED_CANDIDATES,

            "scenario_bank_size":
                N_SEARCH,

            "scenario_evals_per_"
            "stochastic_method":
                SEARCH_SCENARIO_BUDGET,

            "matched":
                True,

            "null_proposals_do_not_"
            "consume_mc_budget":
                True,
        },

        "ortools":
            ort_stats,
    }

    (
        out
        /
        "R3_FAST_SMOKE_REPORT.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
        )
    )

    print(
        "\n===================================="
    )

    print(
        "R3-FAST-SMOKE: PASS"
    )

    print(
        "===================================="
    )

    print(
        f"Train bank      : {N_TRAIN}"
    )

    print(
        f"Validation bank : {N_VALIDATION}"
    )

    print(
        f"Search bank     : {N_SEARCH}"
    )

    print(
        f"Test bank       : {N_TEST}"
    )

    print(
        "Matched stochastic search budget: "
        f"{SEARCH_SCENARIO_BUDGET}"
    )

    print(
        "\nTEST RESULTS "
        "(sorted by CVaR95)\n"
    )

    cols = [
        "method",
        "distance_km",
        "tard_mean",
        "tard_cvar95",
        "on_time_mean",
        "training_runtime_s",
        "search_runtime_s",
        "search_scenario_evals",
        "search_null_proposals",
    ]

    print(
        summary[
            cols
        ].to_string(
            index=False
        )
    )

    print(
        "\nOutput:",
        out.resolve(),
    )


if __name__ == "__main__":
    main()
