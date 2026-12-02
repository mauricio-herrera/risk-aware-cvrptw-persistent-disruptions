from __future__ import annotations

import numpy as np

from revision_pipeline.objective import deterministic_stats, capacities as canonical_capacities


def cp(routes):
    return [list(map(int, r)) for r in routes]


def customers(routes):
    return [
        int(x)
        for r in routes
        for x in r
        if int(x) != 0
    ]


def route_load(route, d):
    w = d.orders.load_kg.to_numpy(float)
    v = d.orders.vol_m3.to_numpy(float)

    nodes = [
        int(x)
        for x in route
        if int(x) != 0
    ]

    return (
        sum(float(w[x - 1]) for x in nodes),
        sum(float(v[x - 1]) for x in nodes),
    )



def feasible(routes, d, K=6, slack=0.15):
    cw, cv = canonical_capacities(d, K, slack)

    for route in routes:
        rw, rv = route_load(route, d)

        if rw > cw + 1e-9:
            return False

        if rv > cv + 1e-9:
            return False

    return True


# ============================================================
# Rank-biased stochastic selection
# ============================================================

def rank_pick(items, q, rng, power=3.0):
    """
    items must already be ordered from most desirable
    for removal to least desirable.

    Random rank-biased ALNS selection:
      index = floor(U^power * n)

    power > 1 favors high-ranked elements while preserving
    stochastic diversity.
    """

    pool = list(items)
    chosen = []

    q = min(int(q), len(pool))

    while pool and len(chosen) < q:
        u = float(rng.random())

        idx = int(
            np.floor(
                (u ** power)
                * len(pool)
            )
        )

        idx = min(
            idx,
            len(pool) - 1,
        )

        chosen.append(
            pool.pop(idx)
        )

    return chosen


# ============================================================
# Destroy operators
# ============================================================

def remove_random(routes, q, d, rng):

    r = cp(routes)
    pool = customers(r)

    if not pool:
        return r, []

    q = min(q, len(pool))

    removed = list(
        map(
            int,
            rng.choice(
                pool,
                q,
                replace=False,
            ),
        )
    )

    S = set(removed)

    partial = [
        [
            x for x in rr
            if x == 0 or x not in S
        ]
        for rr in r
    ]

    return partial, removed


def remove_worst(routes, q, d, rng):

    r = cp(routes)

    ranked = []

    for rr in r:
        for k in range(1, len(rr) - 1):

            a = rr[k - 1]
            x = rr[k]
            b = rr[k + 1]

            saving = (
                d.distance_km[a, x]
                + d.distance_km[x, b]
                - d.distance_km[a, b]
            )

            ranked.append(
                (
                    float(saving),
                    int(x),
                )
            )

    ranked.sort(
        key=lambda z: z[0],
        reverse=True,
    )

    ordered = [
        x for _, x in ranked
    ]

    removed = rank_pick(
        ordered,
        q,
        rng,
        power=3.0,
    )

    S = set(removed)

    partial = [
        [
            x for x in rr
            if x == 0 or x not in S
        ]
        for rr in r
    ]

    return partial, removed


def remove_shaw(routes, q, d, rng):

    r = cp(routes)

    pool = customers(r)

    if not pool:
        return r, []

    eat = d.orders.eat_min.to_numpy(float)
    lat = d.orders.lat_min.to_numpy(float)

    seed = int(
        rng.choice(pool)
    )

    def relatedness(x):
        return (
            float(
                d.distance_km[seed, x]
            )
            +
            0.02
            * (
                abs(
                    eat[seed - 1]
                    - eat[x - 1]
                )
                +
                abs(
                    lat[seed - 1]
                    - lat[x - 1]
                )
            )
        )

    ordered = sorted(
        pool,
        key=relatedness,
    )

    removed = rank_pick(
        ordered,
        q,
        rng,
        power=3.0,
    )

    S = set(removed)

    partial = [
        [
            x for x in rr
            if x == 0 or x not in S
        ]
        for rr in r
    ]

    return partial, removed


# ============================================================
# Randomized regret-2 repair
# ============================================================

def randomized_regret2_repair(
    routes,
    removed,
    d,
    rng,
    K=6,
    slack=0.15,
    customer_rank_power=6.0,
):
    """
    Balanced regret-2 repair.

    Key principles:
    - capacity is a hard constraint;
    - insertion position is always the best feasible one;
    - no artificial Gaussian cost noise;
    - only the choice among high-regret customers is mildly stochastic.

    This preserves solution quality while preventing fully deterministic
    reconstruction of the destroyed solution.
    """

    result = cp(routes)
    left = list(map(int, removed))

    while left:

        customer_candidates = []

        for customer in left:

            insertions = []

            for ri, route in enumerate(result):

                for pos in range(1, len(route)):

                    candidate = cp(result)
                    candidate[ri].insert(
                        pos,
                        customer,
                    )

                    if not feasible(
                        candidate,
                        d,
                        K,
                        slack,
                    ):
                        continue

                    st = deterministic_stats(
                        candidate,
                        d,
                        K,
                        slack,
                    )

                    cost = (
                        st["distance_km"]
                        +
                        2.0
                        * st[
                            "nominal_tardiness_min"
                        ]
                    )

                    insertions.append(
                        (
                            float(cost),
                            int(ri),
                            int(pos),
                        )
                    )

            if not insertions:
                continue

            insertions.sort(
                key=lambda z: z[0]
            )

            best_cost = insertions[0][0]

            if len(insertions) >= 2:
                second_cost = insertions[1][0]
                regret = (
                    second_cost
                    -
                    best_cost
                )
            else:
                regret = 0.0

            customer_candidates.append(
                (
                    float(regret),
                    int(customer),
                    insertions[0],
                )
            )

        if not customer_candidates:
            raise RuntimeError(
                "No capacity-feasible insertion."
            )

        # Highest regret first.
        customer_candidates.sort(
            key=lambda z: z[0],
            reverse=True,
        )

        # Mild rank-biased stochasticity.
        # power=6 strongly favors the top-ranked customer
        # without making the repair completely deterministic.
        u = float(rng.random())

        idx = int(
            np.floor(
                (u ** customer_rank_power)
                * len(customer_candidates)
            )
        )

        idx = min(
            idx,
            len(customer_candidates) - 1,
        )

        _, customer, best_insertion = (
            customer_candidates[idx]
        )

        _, ri, pos = best_insertion

        # IMPORTANT:
        # always use the best insertion position.
        result[ri].insert(
            pos,
            customer,
        )

        left.remove(customer)

    return result


# ============================================================
# Shared fair move
# ============================================================

def fair_move(
    routes,
    d,
    operator,
    q,
    rng,
    K=6,
    slack=0.15,
):

    original = cp(routes)

    if operator == 0:
        partial, removed = remove_random(
            original,
            q,
            d,
            rng,
        )

    elif operator == 1:
        partial, removed = remove_worst(
            original,
            q,
            d,
            rng,
        )

    elif operator == 2:
        partial, removed = remove_shaw(
            original,
            q,
            d,
            rng,
        )

    else:
        raise ValueError(
            f"Unknown operator {operator}"
        )

    try:
        candidate = randomized_regret2_repair(
            partial,
            removed,
            d,
            rng,
            K=K,
            slack=slack,
        )

    except RuntimeError:
        return original

    if not feasible(
        candidate,
        d,
        K,
        slack,
    ):
        return original

    return candidate

def propose_distinct_move(
    routes,
    d,
    operator,
    q,
    rng,
    K=6,
    slack=0.15,
    max_attempts=5,
):
    """
    Shared proposal generator for ALNS and RL.

    Repeats destroy-repair with the same operator when the
    reconstructed candidate is identical to the current solution.
    This avoids spending stochastic objective evaluations on null
    proposals. The rule is identical for every search method.
    """

    original = cp(routes)

    for _ in range(max_attempts):

        candidate = fair_move(
            original,
            d,
            operator,
            q,
            rng,
            K=K,
            slack=slack,
        )

        if candidate != original:
            return candidate

    return original
