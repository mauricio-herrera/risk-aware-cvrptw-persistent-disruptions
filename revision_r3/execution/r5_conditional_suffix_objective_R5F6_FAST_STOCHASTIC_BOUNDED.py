from __future__ import annotations

import math
import time

import numpy as np

from r5_residual_route_FAST_R5H2 import (
    simulate_suffix_from_departure,
)

from r5_suffix_neighborhoods_FAST_R5H2 import (
    cp_route,
    residual_customers,
    sample_q,
    propose_distinct_move,
    nominal_suffix_metrics,
)


ALPHA = 0.95

LAMBDA_DISTANCE = 1.0
LAMBDA_TARDINESS = 2.0

SEARCH_EVALUATED_CANDIDATES = 250
SEARCH_MAX_OPERATOR_DECISIONS = 25000

INITIAL_TEMPERATURE = 5.0
COOLING = 0.995

MAX_DISTINCT_ATTEMPTS = 5


def cvar(
    values,
    alpha=ALPHA,
):

    x = np.asarray(
        values,
        dtype=float,
    )

    if (
        x.ndim != 1
        or
        x.size == 0
    ):
        raise ValueError(
            "CVaR requires non-empty 1D sample."
        )

    var = float(
        np.quantile(
            x,
            alpha,
            method="higher",
        )
    )

    y = np.sort(
        x
    )[::-1]

    tail_mass = (
        (1.0 - alpha)
        *
        len(y)
    )

    nearest = round(
        tail_mass
    )

    if np.isclose(
        tail_mass,
        nearest,
        rtol=0.0,
        atol=1e-10,
    ):
        tail_mass = float(
            nearest
        )

    k = int(
        np.floor(
            tail_mass
        )
    )

    frac = (
        tail_mass - k
    )

    total = (
        float(
            y[:k].sum()
        )
        if k > 0
        else 0.0
    )

    if frac > 1e-12:

        total += (
            frac
            *
            float(
                y[k]
            )
        )

    if tail_mass < 1.0:

        cv = float(
            y[0]
        )

    else:

        cv = (
            total
            /
            tail_mass
        )

    return (
        var,
        float(cv),
    )


def evaluate_suffix_bank(
    route,
    departure_time,
    d,
    bank,
    coupling,
    alpha=ALPHA,
):

    route = cp_route(
        route
    )

    current_node = int(
        route[0]
    )

    remaining_nodes = (
        route[1:]
    )

    rows = [
        simulate_suffix_from_departure(
            current_node,
            remaining_nodes,
            departure_time,
            d,
            scenario,
            bank.hawkes,
            coupling,
        )
        for scenario
        in bank.scenarios
    ]

    tard = np.asarray(
        [
            x[
                "tardiness"
            ]
            for x in rows
        ],
        dtype=float,
    )

    var, cv = cvar(
        tard,
        alpha,
    )

    return {
        "tard_mean":
            float(
                tard.mean()
            ),

        "tard_std":
            float(
                tard.std(ddof=1)
            )
            if len(tard) > 1
            else 0.0,

        "tard_var":
            float(var),

        "tard_cvar":
            float(cv),

        "per_scenario_tardiness":
            tard,
    }


def residual_score(
    route,
    departure_time,
    d,
    risk,
):
    """
    Canonical objective terms that vary under a permutation
    of the fixed residual customer set.

    Capacity penalties are invariant because assignment
    does not change.
    """

    det = nominal_suffix_metrics(
        route,
        d,
        departure_time,
    )

    return float(
        LAMBDA_DISTANCE
        *
        det[
            "distance_km"
        ]
        +
        LAMBDA_TARDINESS
        *
        risk[
            "tard_cvar"
        ]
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
                0.8
                *
                weights[j]
                +
                0.2
                *
                max(
                    observed,
                    1e-6,
                )
            )

    uses[:] = 0
    rewards[:] = 0


def run_alns_cvar_suffix(
    initial_route,
    departure_time,
    d,
    bank,
    coupling,
    seed,
):

    rng = np.random.default_rng(
        seed
    )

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

    current = cp_route(
        initial_route
    )

    initial_customers = sorted(
        residual_customers(
            current
        )
    )

    current_risk = (
        evaluate_suffix_bank(
            current,
            departure_time,
            d,
            bank,
            coupling,
            ALPHA,
        )
    )

    scenario_evals = len(
        bank.scenarios
    )

    current_score = (
        residual_score(
            current,
            departure_time,
            d,
            current_risk,
        )
    )

    best = cp_route(
        current
    )

    best_score = float(
        current_score
    )

    evaluated = 0
    decisions = 0
    nulls = 0

    temperature = float(
        INITIAL_TEMPERATURE
    )

    rows = []

    start = time.perf_counter()

    while (
        evaluated
        <
        SEARCH_EVALUATED_CANDIDATES
        and
        decisions
        <
        SEARCH_MAX_OPERATOR_DECISIONS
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
            len(
                initial_customers
            ),
            rng,
        )

        candidate = (
            propose_distinct_move(
                current,
                d,
                operator,
                q,
                departure_time,
                rng,
                max_attempts=
                    MAX_DISTINCT_ATTEMPTS,
            )
        )

        uses[
            operator
        ] += 1

        if candidate == current:

            nulls += 1

            # R5-F2 bounded-memory semantics:
            # null proposals are counted exactly but
            # are not retained individually in history.
            # RNG/state/search semantics are unchanged.

            if (
                decisions % 25
                ==
                0
            ):

                update_weights(
                    weights,
                    uses,
                    rewards,
                )

            continue

        if (
            candidate[0]
            !=
            initial_route[0]
        ):
            raise RuntimeError(
                "Current node changed."
            )

        if candidate[-1] != 0:

            raise RuntimeError(
                "Final depot changed."
            )

        if sorted(
            residual_customers(
                candidate
            )
        ) != initial_customers:

            raise RuntimeError(
                "Residual assignment changed."
            )

        candidate_risk = (
            evaluate_suffix_bank(
                candidate,
                departure_time,
                d,
                bank,
                coupling,
                ALPHA,
            )
        )

        scenario_evals += len(
            bank.scenarios
        )

        evaluated += 1

        candidate_score = (
            residual_score(
                candidate,
                departure_time,
                d,
                candidate_risk,
            )
        )

        accepted = accept_sa(
            current_score,
            candidate_score,
            temperature,
            rng,
        )

        award = 0.0

        if (
            candidate_score
            <
            best_score
        ):

            best = cp_route(
                candidate
            )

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

        rewards[
            operator
        ] += award

        if accepted:

            current = candidate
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
                int(
                    accepted
                ),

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

            "w_random":
                float(
                    weights[0]
                ),

            "w_worst":
                float(
                    weights[1]
                ),

            "w_shaw":
                float(
                    weights[2]
                ),

            "temperature":
                float(
                    temperature
                ),
        })

        # Same semantics as frozen R3:
        # null proposals DO NOT cool.
        temperature *= COOLING

        if (
            decisions % 25
            ==
            0
        ):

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
        "route":
            best,

        "best_score":
            float(
                best_score
            ),

        "scenario_evals":
            int(
                scenario_evals
            ),

        "evaluated_candidates":
            int(
                evaluated
            ),

        "operator_decisions":
            int(
                decisions
            ),

        "null_proposals":
            int(
                nulls
            ),

        "target_evaluated_candidates":
            int(
                SEARCH_EVALUATED_CANDIDATES
            ),

        "max_operator_decisions":
            int(
                SEARCH_MAX_OPERATOR_DECISIONS
            ),

        "target_reached":
            bool(
                evaluated
                >=
                SEARCH_EVALUATED_CANDIDATES
            ),

        "termination_reason":
            (
                "target_candidates"
                if
                evaluated
                >=
                SEARCH_EVALUATED_CANDIDATES
                else
                "decision_cap"
            ),

        "runtime_s":
            float(
                runtime
            ),

        "final_weights":
            [
                float(x)
                for x in weights
            ],

        "log":
            rows,
    }
