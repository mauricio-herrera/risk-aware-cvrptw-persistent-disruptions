from __future__ import annotations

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
    ALNSConfig,
)
from revision_pipeline.data import load_day_data, characterize_day
from revision_pipeline.routing import solve_ortools, integerization_audit
from revision_pipeline.scenarios import generate_bank
from revision_pipeline.stochastic import omi, multiplier
from revision_pipeline.objective import (
    deterministic_stats,
    score,
    capacities,
)
from revision_pipeline.neighborhoods import (
    remove_random,
    remove_worst,
    remove_shaw,
)


# ============================================================
# R2A FIXED PROTOCOL
# ============================================================

DAY = 1
K = 6
CAPACITY_SLACK = 0.15
ALPHA = 0.95

N_SEARCH = 25
N_VALIDATION = 25
N_TEST = 500

SEED_SEARCH = 21001
SEED_VALIDATION = 22001
SEED_TEST = 23001

# Exact budget:
#
# ALNS:
# (1 initial + 219 candidates) * 25 = 5500
#
# RL:
# 10 episodes *
# [(1 initial + 20 candidates)*25 + validation*25]
# = 5500
#
ALNS_ITERATIONS = 219
RL_EPISODES = 10
RL_STEPS = 20

TARGET_STOCHASTIC_BUDGET = 5500

Q_REMOVE = 4
HIDDEN_DIM = 64
LR = 1e-3
GAMMA = 0.99

SEED_ALNS_NOMINAL = 31001
SEED_ALNS_STOCHASTIC = 32001

SEED_RL_FF = 33001
SEED_RL_GRU = 34001


# ============================================================
# Helpers
# ============================================================

def copy_routes(routes):
    return [list(map(int, r)) for r in routes]


def save_routes(path, routes):
    Path(path).write_text(
        json.dumps(copy_routes(routes), indent=2)
    )


def route_load(route, d):
    w = d.orders.load_kg.to_numpy(float)
    v = d.orders.vol_m3.to_numpy(float)

    customers = [int(x) for x in route if int(x) != 0]

    rw = sum(float(w[x - 1]) for x in customers)
    rv = sum(float(v[x - 1]) for x in customers)

    return rw, rv


def capacity_feasible(routes, d):
    cw, cv = capacities(d, K, CAPACITY_SLACK)

    for r in routes:
        rw, rv = route_load(r, d)

        if rw > cw + 1e-9:
            return False

        if rv > cv + 1e-9:
            return False

    return True


def capacity_utilization(routes, d):
    cw, cv = capacities(d, K, CAPACITY_SLACK)

    uw = []
    uv = []

    for r in routes:
        rw, rv = route_load(r, d)

        uw.append(rw / max(cw, 1e-12))
        uv.append(rv / max(cv, 1e-12))

    return max(uw, default=0.0), max(uv, default=0.0)


# ============================================================
# Corrected trajectory simulator
# ============================================================

def simulate_corrected(routes, d, scenario, bank, coupling):

    o = d.orders

    eat = o.eat_min.to_numpy(float)
    lat = o.lat_min.to_numpy(float)
    service = o.service_time_min.to_numpy(float)

    total_tard = 0.0
    total_dist = 0.0
    max_tard = 0.0

    late = 0
    served = 0

    exposures = []

    for route in routes:

        if int(route[0]) != 0 or int(route[-1]) != 0:
            raise ValueError(
                "Every route must start and end at depot 0."
            )

        t = 0.0
        prev = 0

        for node_raw in route[1:]:

            node = int(node_raw)

            # Actual departure occurs AFTER service at previous customer.
            departure = (
                t
                if prev == 0
                else t + float(service[prev - 1])
            )

            current_omi = omi(
                scenario.events,
                departure,
                bank.hawkes,
            )

            exposures.append(current_omi)

            travel = (
                float(scenario.base_tt_min[prev, node])
                *
                multiplier(
                    scenario.events,
                    departure,
                    bank.hawkes,
                    coupling,
                )
            )

            t = departure + travel

            total_dist += float(
                d.distance_km[prev, node]
            )

            if node != 0:

                served += 1

                # Waiting is explicitly allowed.
                t = max(
                    t,
                    float(eat[node - 1])
                )

                tard = max(
                    0.0,
                    t - float(lat[node - 1])
                )

                total_tard += tard
                max_tard = max(max_tard, tard)

                if tard > 1e-9:
                    late += 1

            prev = node

    ex = np.asarray(exposures, dtype=float)

    return {
        "tardiness": float(total_tard),
        "distance": float(total_dist),
        "on_time": 1.0 - late / max(served, 1),
        "max_tardiness": float(max_tard),
        "omi_exposure_mean":
            float(ex.mean()) if ex.size else 0.0,
        "omi_exposure_max":
            float(ex.max()) if ex.size else 0.0,
    }


def cvar(values, alpha=0.95):
    """
    Empirical VaR and CVaR / expected shortfall.

    CVaR is the mean of exactly the worst (1-alpha)
    empirical probability mass. This remains correct when
    there is an atom at VaR, including VaR = 0.
    """

    x = np.asarray(values, dtype=float)

    if x.ndim != 1 or x.size == 0:
        raise ValueError(
            "CVaR requires a non-empty 1D sample."
        )

    if not (0.0 <= alpha < 1.0):
        raise ValueError(
            "alpha must satisfy 0 <= alpha < 1."
        )

    # VaR is reported separately.
    var = float(
        np.quantile(
            x,
            alpha,
            method="higher",
        )
    )

    # Sort from worst to best.
    y = np.sort(x)[::-1]

    tail_mass = (
        (1.0 - alpha)
        * len(y)
    )

    # Remove floating-point artifacts around integers.
    nearest = round(tail_mass)

    if np.isclose(
        tail_mass,
        nearest,
        rtol=0.0,
        atol=1e-10,
    ):
        tail_mass = float(nearest)

    k = int(np.floor(tail_mass))
    frac = tail_mass - k

    total = (
        float(y[:k].sum())
        if k > 0
        else 0.0
    )

    if frac > 1e-12:
        total += (
            frac
            * float(y[k])
        )

    # When the empirical tail mass is smaller than one
    # observation, the expected shortfall equals the worst
    # observation.
    if tail_mass < 1.0:
        cvar_value = float(y[0])
    else:
        cvar_value = (
            total
            / tail_mass
        )

    return var, float(cvar_value)


def evaluate_corrected(
    routes,
    d,
    bank,
    coupling,
    alpha=0.95,
):

    rows = [
        simulate_corrected(
            routes,
            d,
            scenario,
            bank,
            coupling,
        )
        for scenario in bank.scenarios
    ]

    tard = np.asarray(
        [r["tardiness"] for r in rows],
        dtype=float,
    )

    on_time = np.asarray(
        [r["on_time"] for r in rows],
        dtype=float,
    )

    max_tard = np.asarray(
        [r["max_tardiness"] for r in rows],
        dtype=float,
    )

    exposure_mean = np.asarray(
        [r["omi_exposure_mean"] for r in rows],
        dtype=float,
    )

    exposure_max = np.asarray(
        [r["omi_exposure_max"] for r in rows],
        dtype=float,
    )

    var, cv = cvar(tard, alpha)

    return {
        "tard_mean":
            float(tard.mean()),

        "tard_std":
            float(tard.std(ddof=1))
            if len(tard) > 1
            else 0.0,

        "tard_var":
            var,

        "tard_cvar":
            cv,

        "on_time_mean":
            float(on_time.mean()),

        "max_tard_mean":
            float(max_tard.mean()),

        "omi_exposure_mean":
            float(exposure_mean.mean()),

        "omi_exposure_max":
            float(exposure_max.mean()),

        "per_scenario_tardiness":
            tard,
    }


# ============================================================
# Fair capacity-feasible destroy-repair
# ============================================================

def regret2_capacity_repair(
    routes,
    removed,
    d,
):

    result = copy_routes(routes)
    remaining = list(map(int, removed))

    while remaining:

        selected = None
        selected_regret = -np.inf

        for customer in remaining:

            options = []

            for route_idx, route in enumerate(result):

                for pos in range(1, len(route)):

                    candidate = copy_routes(result)

                    candidate[route_idx].insert(
                        pos,
                        customer,
                    )

                    if not capacity_feasible(
                        candidate,
                        d,
                    ):
                        continue

                    st = deterministic_stats(
                        candidate,
                        d,
                        K,
                        CAPACITY_SLACK,
                    )

                    value = (
                        st["distance_km"]
                        +
                        2.0
                        *
                        st[
                            "nominal_tardiness_min"
                        ]
                    )

                    options.append(
                        (
                            value,
                            route_idx,
                            pos,
                        )
                    )

            if not options:
                continue

            options.sort(
                key=lambda x: x[0]
            )

            if len(options) > 1:
                regret = (
                    options[1][0]
                    -
                    options[0][0]
                )
            else:
                regret = 0.0

            if regret > selected_regret:

                selected_regret = regret

                selected = (
                    customer,
                    options[0][1],
                    options[0][2],
                )

        if selected is None:

            raise RuntimeError(
                "No capacity-feasible "
                "regret-2 insertion."
            )

        customer, route_idx, pos = selected

        result[route_idx].insert(
            pos,
            customer,
        )

        remaining.remove(customer)

    return result


def fair_move(
    routes,
    d,
    operator,
    q,
    rng,
):

    original = copy_routes(routes)

    if operator == 0:

        partial, removed = remove_random(
            routes,
            q,
            rng,
        )

    elif operator == 1:

        partial, removed = remove_worst(
            routes,
            q,
            d,
            rng,
        )

    else:

        partial, removed = remove_shaw(
            routes,
            q,
            d,
            rng,
        )

    try:

        candidate = regret2_capacity_repair(
            partial,
            removed,
            d,
        )

    except RuntimeError:

        return original

    if not capacity_feasible(
        candidate,
        d,
    ):
        return original

    return candidate


# ============================================================
# Exact budget accounting
# ============================================================

class Counter:

    def __init__(self):

        self.search = 0
        self.validation = 0
        self.deterministic = 0

    @property
    def stochastic_total(self):

        return (
            self.search
            +
            self.validation
        )


def counted_risk(
    routes,
    d,
    bank,
    coupling,
    counter,
    phase,
):

    if phase == "search":

        counter.search += len(bank)

    elif phase == "validation":

        counter.validation += len(bank)

    else:

        raise ValueError(phase)

    return evaluate_corrected(
        routes,
        d,
        bank,
        coupling,
        ALPHA,
    )


def counted_det(
    routes,
    d,
    counter,
):

    counter.deterministic += 1

    return deterministic_stats(
        routes,
        d,
        K,
        CAPACITY_SLACK,
    )


# ============================================================
# Adaptive ALNS
# ============================================================

def run_alns(
    d,
    initial,
    scorer,
    seed,
):

    rng = np.random.default_rng(seed)

    start = time.perf_counter()

    current = copy_routes(initial)

    current_score = scorer(current)

    best = copy_routes(current)
    best_score = current_score

    weights = np.ones(3)

    use = np.zeros(3)
    rewards = np.zeros(3)

    temperature = 5.0

    rows = []

    for iteration in range(
        1,
        ALNS_ITERATIONS + 1,
    ):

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

        candidate = fair_move(
            current,
            d,
            operator,
            Q_REMOVE,
            rng,
        )

        candidate_score = scorer(
            candidate
        )

        delta = (
            candidate_score
            -
            current_score
        )

        accepted = (
            delta <= 0
            or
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

        award = 0.0

        if candidate_score < best_score:

            best = copy_routes(candidate)

            best_score = candidate_score

            award = 8.0

        elif candidate_score < current_score:

            award = 4.0

        elif accepted:

            award = 1.0

        if accepted:

            current = candidate

            current_score = candidate_score

        use[operator] += 1

        rewards[operator] += award

        temperature *= 0.995

        if iteration % 25 == 0:

            for j in range(3):

                if use[j] > 0:

                    observed = (
                        rewards[j]
                        /
                        use[j]
                    )

                    weights[j] = (
                        0.8 * weights[j]
                        +
                        0.2
                        *
                        max(
                            observed,
                            1e-6,
                        )
                    )

            use[:] = 0
            rewards[:] = 0

        rows.append({
            "iteration":
                iteration,

            "current_score":
                current_score,

            "best_score":
                best_score,

            "operator":
                operator,

            "accepted":
                int(accepted),

            "w_random":
                weights[0],

            "w_worst":
                weights[1],

            "w_shaw":
                weights[2],
        })

    runtime = (
        time.perf_counter()
        -
        start
    )

    return (
        best,
        float(best_score),
        pd.DataFrame(rows),
        float(runtime),
    )


# ============================================================
# RL policies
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
            9,
            HIDDEN_DIM,
            batch_first=True,
        )

        self.head = nn.Linear(
            HIDDEN_DIM,
            3,
        )

    def forward(
        self,
        x,
        h=None,
    ):

        y, h2 = self.gru(
            x,
            h,
        )

        return (
            self.head(
                y[:, -1]
            ),
            h2,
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
            /
            max(
                initial_distance,
                1.0,
            ),

            det[
                "nominal_tardiness_min"
            ]
            /
            tw_scale,

            max_w_util,

            max_v_util,

            risk["tard_mean"]
            /
            tw_scale,

            risk["tard_std"]
            /
            tw_scale,

            risk["on_time_mean"],

            risk[
                "omi_exposure_mean"
            ],

            risk[
                "omi_exposure_max"
            ],
        ],
        dtype=np.float32,
    )


def train_rl(
    d,
    initial,
    search_bank,
    validation_bank,
    coupling,
    objective,
    policy_type,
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

    counter = Counter()

    initial_det = deterministic_stats(
        initial,
        d,
        K,
        CAPACITY_SLACK,
    )

    initial_distance = (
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

    best = copy_routes(initial)

    best_validation = np.inf

    log_rows = []

    start = time.perf_counter()

    for episode in range(
        1,
        RL_EPISODES + 1,
    ):

        routes = copy_routes(initial)

        det = counted_det(
            routes,
            d,
            counter,
        )

        risk = counted_risk(
            routes,
            d,
            search_bank,
            coupling,
            counter,
            "search",
        )

        current_score = score(
            det,
            risk,
            objective,
        )

        hidden = None

        log_probs = []
        rewards = []
        actions = []

        for step in range(
            RL_STEPS
        ):

            state = state_vector(
                routes,
                d,
                det,
                risk,
                initial_distance,
                tw_scale,
            )

            x = torch.tensor(
                state,
                dtype=torch.float32,
            )

            if policy_type == "ff":

                logits = policy(
                    x.view(1, -1)
                )

            else:

                logits, hidden = policy(
                    x.view(1, 1, -1),
                    hidden,
                )

            distribution = (
                torch.distributions
                .Categorical(
                    logits=logits
                )
            )

            action_tensor = (
                distribution.sample()
            )

            action = int(
                action_tensor.item()
            )

            candidate = fair_move(
                routes,
                d,
                action,
                Q_REMOVE,
                rng,
            )

            candidate_det = (
                counted_det(
                    candidate,
                    d,
                    counter,
                )
            )

            candidate_risk = (
                counted_risk(
                    candidate,
                    d,
                    search_bank,
                    coupling,
                    counter,
                    "search",
                )
            )

            candidate_score = score(
                candidate_det,
                candidate_risk,
                objective,
            )

            reward = (
                current_score
                -
                candidate_score
            )

            log_probs.append(
                distribution
                .log_prob(
                    action_tensor
                )
                .squeeze()
            )

            rewards.append(
                float(reward)
            )

            actions.append(action)

            # The operator changes the search state.
            routes = candidate

            det = candidate_det
            risk = candidate_risk

            current_score = (
                candidate_score
            )

        # REINFORCE returns
        G = 0.0

        returns = []

        for reward in rewards[::-1]:

            G = (
                reward
                +
                GAMMA * G
            )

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

        loss = -(
            torch.stack(
                log_probs
            )
            *
            returns
        ).sum()

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        val_det = counted_det(
            routes,
            d,
            counter,
        )

        val_risk = counted_risk(
            routes,
            d,
            validation_bank,
            coupling,
            counter,
            "validation",
        )

        val_score = score(
            val_det,
            val_risk,
            objective,
        )

        if val_score < best_validation:

            best_validation = val_score

            best = copy_routes(
                routes
            )

        log_rows.append({
            "episode":
                episode,

            "loss":
                float(
                    loss.detach()
                ),

            "validation_score":
                float(
                    val_score
                ),

            "best_validation_score":
                float(
                    best_validation
                ),

            "reward_sum":
                float(
                    sum(rewards)
                ),

            "random_fraction":
                actions.count(0)
                /
                len(actions),

            "worst_fraction":
                actions.count(1)
                /
                len(actions),

            "shaw_fraction":
                actions.count(2)
                /
                len(actions),
        })

    runtime = (
        time.perf_counter()
        -
        start
    )

    return (
        best,
        float(best_validation),
        pd.DataFrame(log_rows),
        policy,
        counter,
        float(runtime),
    )


# ============================================================
# Main R2A
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        required=True,
    )

    parser.add_argument(
        "--out",
        default="R2A_DAY1_OUTPUT",
    )

    args = parser.parse_args()

    output = Path(args.out)

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    for sub in [
        "routes",
        "logs",
        "metadata",
        "paired",
    ]:
        (
            output / sub
        ).mkdir(
            exist_ok=True
        )

    d = load_day_data(
        args.data_root,
        DAY,
    )

    scaling = ScalingConfig()

    horizon = float(
        d.orders.lat_min.max()
        +
        60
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
        "\nGenerating frozen "
        "scenario banks..."
    )

    t0 = time.perf_counter()

    search_bank = generate_bank(
        d,
        hawkes,
        scenario_cfg,
        N_SEARCH,
        SEED_SEARCH,
    )

    validation_bank = generate_bank(
        d,
        hawkes,
        scenario_cfg,
        N_VALIDATION,
        SEED_VALIDATION,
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
        t0
    )

    bank_meta = {
        "search": {
            "n": N_SEARCH,
            "master_seed":
                SEED_SEARCH,
            "scenario_seeds":
                [
                    int(s.seed)
                    for s
                    in search_bank.scenarios
                ],
        },
        "validation": {
            "n":
                N_VALIDATION,
            "master_seed":
                SEED_VALIDATION,
            "scenario_seeds":
                [
                    int(s.seed)
                    for s
                    in validation_bank.scenarios
                ],
        },
        "test": {
            "n":
                N_TEST,
            "master_seed":
                SEED_TEST,
            "scenario_seeds":
                [
                    int(s.seed)
                    for s
                    in test_bank.scenarios
                ],
        },
    }

    (
        output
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

    print(
        "Generating common "
        "OR-Tools starting solution..."
    )

    t0 = time.perf_counter()

    initial, ort_det = solve_ortools(
        d,
        scaling,
        K=K,
        slack=CAPACITY_SLACK,
        time_limit_s=60,
    )

    ort_runtime = (
        time.perf_counter()
        -
        t0
    )

    if not capacity_feasible(
        initial,
        d,
    ):
        raise RuntimeError(
            "OR-Tools capacity gate failed."
        )

    save_routes(
        output
        /
        "routes"
        /
        "OR-Tools.json",
        initial,
    )

    methods = {
        "OR-Tools":
            initial,
    }

    runtimes = {
        "OR-Tools":
            ort_runtime,
    }

    budgets = {
        "OR-Tools": {
            "search":
                0,

            "validation":
                0,

            "total":
                0,
        }
    }

    # --------------------------------------------------------
    # ALNS nominal
    # --------------------------------------------------------

    print(
        "Running "
        "ALNS-Nominal..."
    )

    nominal_counter = Counter()

    def nominal_scorer(routes):

        det = counted_det(
            routes,
            d,
            nominal_counter,
        )

        # Hard capacity is already enforced.
        return (
            det["distance_km"]
            +
            2.0
            *
            det[
                "nominal_tardiness_min"
            ]
        )

    (
        routes,
        _,
        hist,
        runtime,
    ) = run_alns(
        d,
        initial,
        nominal_scorer,
        SEED_ALNS_NOMINAL,
    )

    methods[
        "ALNS-Nominal"
    ] = routes

    runtimes[
        "ALNS-Nominal"
    ] = runtime

    budgets[
        "ALNS-Nominal"
    ] = {
        "search": 0,
        "validation": 0,
        "total": 0,
    }

    hist.to_csv(
        output
        /
        "logs"
        /
        "ALNS-Nominal.csv",
        index=False,
    )

    save_routes(
        output
        /
        "routes"
        /
        "ALNS-Nominal.json",
        routes,
    )

    # --------------------------------------------------------
    # ALNS Mean / CVaR
    # --------------------------------------------------------

    for risk_mode in [
        "mean",
        "cvar",
    ]:

        label = (
            "Mean"
            if risk_mode == "mean"
            else "CVaR"
        )

        name = (
            f"ALNS-{label}"
        )

        print(
            f"Running {name}..."
        )

        objective = ObjectiveConfig(
            risk_mode=risk_mode,
            alpha=ALPHA,
        )

        counter = Counter()

        def stochastic_scorer(
            routes,
            _counter=counter,
            _objective=objective,
        ):

            det = counted_det(
                routes,
                d,
                _counter,
            )

            risk = counted_risk(
                routes,
                d,
                search_bank,
                coupling,
                _counter,
                "search",
            )

            return score(
                det,
                risk,
                _objective,
            )

        (
            routes,
            _,
            hist,
            runtime,
        ) = run_alns(
            d,
            initial,
            stochastic_scorer,
            SEED_ALNS_STOCHASTIC,
        )

        if not capacity_feasible(
            routes,
            d,
        ):
            raise RuntimeError(
                f"{name} capacity gate failed."
            )

        methods[name] = routes
        runtimes[name] = runtime

        budgets[name] = {
            "search":
                counter.search,

            "validation":
                counter.validation,

            "total":
                counter.stochastic_total,
        }

        hist.to_csv(
            output
            /
            "logs"
            /
            f"{name}.csv",
            index=False,
        )

        save_routes(
            output
            /
            "routes"
            /
            f"{name}.json",
            routes,
        )

    # --------------------------------------------------------
    # RL
    # --------------------------------------------------------

    for policy_type, seed in [
        ("ff", SEED_RL_FF),
        ("gru", SEED_RL_GRU),
    ]:

        for risk_mode in [
            "mean",
            "cvar",
        ]:

            risk_label = (
                "Mean"
                if risk_mode == "mean"
                else "CVaR"
            )

            name = (
                f"RL-"
                f"{policy_type.upper()}-"
                f"{risk_label}"
            )

            print(
                f"Running {name}..."
            )

            objective = ObjectiveConfig(
                risk_mode=risk_mode,
                alpha=ALPHA,
            )

            (
                routes,
                best_val,
                log,
                policy,
                counter,
                runtime,
            ) = train_rl(
                d,
                initial,
                search_bank,
                validation_bank,
                coupling,
                objective,
                policy_type,
                seed,
            )

            if not capacity_feasible(
                routes,
                d,
            ):
                raise RuntimeError(
                    f"{name} capacity gate failed."
                )

            methods[name] = routes
            runtimes[name] = runtime

            budgets[name] = {
                "search":
                    counter.search,

                "validation":
                    counter.validation,

                "total":
                    counter.stochastic_total,
            }

            log.to_csv(
                output
                /
                "logs"
                /
                f"{name}.csv",
                index=False,
            )

            save_routes(
                output
                /
                "routes"
                /
                f"{name}.json",
                routes,
            )

            torch.save(
                policy.state_dict(),
                output
                /
                "logs"
                /
                f"{name}.pt",
            )

    # --------------------------------------------------------
    # HARD FAIRNESS GATE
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

        got = budgets[name][
            "total"
        ]

        if got != (
            TARGET_STOCHASTIC_BUDGET
        ):

            raise RuntimeError(
                f"Budget mismatch "
                f"for {name}: "
                f"{got} != "
                f"{TARGET_STOCHASTIC_BUDGET}"
            )

    # --------------------------------------------------------
    # COMMON INDEPENDENT TEST BANK
    # --------------------------------------------------------

    print(
        "Evaluating all methods "
        "on common test bank..."
    )

    summary_rows = []
    per_scenario_rows = []

    for name, routes in methods.items():

        t0 = time.perf_counter()

        risk = evaluate_corrected(
            routes,
            d,
            test_bank,
            coupling,
            ALPHA,
        )

        test_runtime = (
            time.perf_counter()
            -
            t0
        )

        det = deterministic_stats(
            routes,
            d,
            K,
            CAPACITY_SLACK,
        )

        obj_mean = ObjectiveConfig(
            risk_mode="mean",
            alpha=ALPHA,
        )

        obj_cvar = ObjectiveConfig(
            risk_mode="cvar",
            alpha=ALPHA,
        )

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
                risk["max_tard_mean"],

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

            "search_runtime_s":
                runtimes[name],

            "test_runtime_s":
                test_runtime,

            "search_scenario_evals":
                budgets[name][
                    "search"
                ],

            "validation_scenario_evals":
                budgets[name][
                    "validation"
                ],

            "stochastic_budget":
                budgets[name][
                    "total"
                ],

            "capacity_feasible":
                capacity_feasible(
                    routes,
                    d,
                ),
        })

        for scenario_id, tard in enumerate(
            risk[
                "per_scenario_tardiness"
            ]
        ):

            per_scenario_rows.append({
                "scenario_id":
                    scenario_id,

                "method":
                    name,

                "tardiness":
                    float(tard),
            })

    summary = pd.DataFrame(
        summary_rows
    )

    summary = summary.sort_values(
        "tard_cvar95"
    )

    summary.to_csv(
        output
        /
        "summary.csv",
        index=False,
    )

    per_scenario = pd.DataFrame(
        per_scenario_rows
    )

    per_scenario.to_csv(
        output
        /
        "paired"
        /
        "per_scenario_tardiness.csv",
        index=False,
    )

    budget_df = pd.DataFrame([
        {
            "method":
                name,

            **values,
        }
        for name, values
        in budgets.items()
    ])

    budget_df.to_csv(
        output
        /
        "budget_audit.csv",
        index=False,
    )

    # Simple paired descriptive comparisons.
    wide = per_scenario.pivot(
        index="scenario_id",
        columns="method",
        values="tardiness",
    )

    comparison_rows = []

    for reference in [
        "OR-Tools",
        "ALNS-CVaR",
    ]:

        for name in wide.columns:

            if name == reference:
                continue

            delta = (
                wide[name]
                -
                wide[reference]
            )

            comparison_rows.append({
                "method":
                    name,

                "reference":
                    reference,

                "mean_paired_tardiness_difference":
                    float(
                        delta.mean()
                    ),

                "median_paired_tardiness_difference":
                    float(
                        delta.median()
                    ),

                "fraction_scenarios_lower_tardiness":
                    float(
                        (
                            delta < 0
                        ).mean()
                    ),
            })

    pd.DataFrame(
        comparison_rows
    ).to_csv(
        output
        /
        "paired"
        /
        "paired_comparisons.csv",
        index=False,
    )

    report = {
        "status":
            "PASS",

        "stage":
            "R2A Day-1 Fairness Pilot",

        "warning":
            "Pilot only; not final manuscript evidence.",

        "machine":
            platform.machine(),

        "python":
            platform.python_version(),

        "torch":
            torch.__version__,

        "torch_device":
            "cpu",

        "day_characterization":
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

        "scenario_banks": {
            "search":
                N_SEARCH,

            "validation":
                N_VALIDATION,

            "test":
                N_TEST,
        },

        "scenario_seeds": {
            "search":
                SEED_SEARCH,

            "validation":
                SEED_VALIDATION,

            "test":
                SEED_TEST,
        },

        "bank_generation_runtime_s":
            bank_runtime,

        "stochastic_budget_target":
            TARGET_STOCHASTIC_BUDGET,

        "all_stochastic_methods_budget_matched":
            True,

        "ortools_initial":
            ort_det,
    }

    (
        output
        /
        "R2A_REPORT.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
        )
    )

    print(
        "\n========================================"
    )

    print(
        "R2A DAY-1 FAIRNESS PILOT: PASS"
    )

    print(
        "========================================"
    )

    print(
        f"Search bank      : {N_SEARCH}"
    )

    print(
        f"Validation bank  : {N_VALIDATION}"
    )

    print(
        f"Test bank        : {N_TEST}"
    )

    print(
        "Matched budget   : "
        f"{TARGET_STOCHASTIC_BUDGET}"
    )

    print(
        "\nTEST RESULTS "
        "(sorted by CVaR95)\n"
    )

    print(
        summary[
            [
                "method",
                "distance_km",
                "tard_mean",
                "tard_cvar95",
                "on_time_mean",
                "search_runtime_s",
                "stochastic_budget",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\nOutput:",
        output.resolve(),
    )


if __name__ == "__main__":
    main()
