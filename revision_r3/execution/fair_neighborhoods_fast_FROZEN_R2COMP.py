from __future__ import annotations

import numpy as np

# IMPORTANT:
# Destroy operators and canonical final feasibility gate are imported
# from the already-frozen V3 neighborhood implementation.
from fair_neighborhoods import (
    cp,
    remove_random,
    remove_worst,
    remove_shaw,
    feasible,
)

from revision_pipeline.objective import (
    capacities as canonical_capacities,
    deterministic_stats,
)


# ============================================================
# Pure-array deterministic route evaluator
# ============================================================

def _arrays(d):
    """
    Extract NumPy arrays once, outside inner insertion loops.
    """

    o = d.orders

    return {
        "eat": o.eat_min.to_numpy(float),
        "lat": o.lat_min.to_numpy(float),
        "serv": o.service_time_min.to_numpy(float),
        "w": o.load_kg.to_numpy(float),
        "v": o.vol_m3.to_numpy(float),
        "time": np.asarray(d.time_mode),
        "dist": np.asarray(d.distance_km),
    }


def _route_metrics(route, a):
    """
    Exact route-level counterpart of canonical deterministic_stats().

    Returns:
      distance
      nominal tardiness
      weight
      volume

    Semantics intentionally reproduce revision_pipeline.objective:
      - t starts at zero for every vehicle;
      - service of previous customer is added before travel;
      - waiting until EAT is permitted;
      - tardiness is accumulated at customer arrival;
      - depot has no waiting/tardiness.
    """

    eat = a["eat"]
    lat = a["lat"]
    serv = a["serv"]
    w = a["w"]
    v = a["v"]
    time_mode = a["time"]
    distance = a["dist"]

    dist = 0.0
    tard = 0.0
    load_w = 0.0
    load_v = 0.0

    t = 0.0
    prev = 0

    for node_raw in route[1:]:

        x = int(node_raw)

        if prev != 0:
            t += float(serv[prev - 1])

        t += float(time_mode[prev, x])

        dist += float(distance[prev, x])

        if x != 0:

            load_w += float(w[x - 1])
            load_v += float(v[x - 1])

            t = max(
                t,
                float(eat[x - 1]),
            )

            tard += max(
                0.0,
                t - float(lat[x - 1]),
            )

        prev = x

    return (
        float(dist),
        float(tard),
        float(load_w),
        float(load_v),
    )


def _metrics_after_insertion(
    route,
    pos,
    customer,
    a,
):
    """
    Evaluate only the affected route.

    No full CVRPTW solution is copied or rescored.
    """

    candidate_route = (
        route[:pos]
        + [int(customer)]
        + route[pos:]
    )

    return _route_metrics(
        candidate_route,
        a,
    )


def fast_deterministic_stats(
    routes,
    d,
    K=6,
    slack=0.15,
):
    """
    Independent fast implementation for validation.

    This is not required by the repair itself, but lets us test
    numerical equivalence against canonical deterministic_stats().
    """

    a = _arrays(d)

    cw, cv = canonical_capacities(
        d,
        K,
        slack,
    )

    dist = 0.0
    tard = 0.0
    ow = 0.0
    ov = 0.0

    for route in routes:

        rd, rt, rw, rv = (
            _route_metrics(
                route,
                a,
            )
        )

        dist += rd
        tard += rt

        ow += max(
            0.0,
            rw - cw,
        )

        ov += max(
            0.0,
            rv - cv,
        )

    return {
        "distance_km": float(dist),
        "nominal_tardiness_min": float(tard),
        "over_weight_kg": float(ow),
        "over_volume_m3": float(ov),
    }


# ============================================================
# FAST but mathematically equivalent balanced regret-2
# ============================================================

# ============================================================
# Canonical resolution of numerically tied top insertions
# ============================================================

_CANONICAL_COST_TOL = 1e-9


def _canonicalize_top_insertions(
    result,
    customer,
    insertions,
    d,
    K,
    slack,
    tol=_CANONICAL_COST_TOL,
):
    """
    Resolve the best and second-best insertion using the canonical
    deterministic_stats arithmetic.

    The fast route-level scorer is used for all insertion positions.
    Only candidates numerically close enough to influence first or
    second place are rescored canonically.

    This preserves the frozen V3 floating-point tie-breaking while
    avoiding thousands of full-solution evaluations.
    """

    if not insertions:
        return []

    # insertions already contain:
    # (fast_cost, route_index, position)

    insertions = sorted(insertions)

    # To determine regret we only need the first two canonical
    # insertion costs. Include every fast candidate that is close
    # enough to the current second-place boundary that roundoff
    # could alter the ordering.

    boundary_index = min(
        1,
        len(insertions) - 1,
    )

    cutoff = (
        float(insertions[boundary_index][0])
        + float(tol)
    )

    contenders = [
        item
        for item in insertions
        if float(item[0]) <= cutoff
    ]

    canonical = []

    for _, ri, pos in contenders:

        candidate = cp(result)

        candidate[ri].insert(
            pos,
            int(customer),
        )

        st = deterministic_stats(
            candidate,
            d,
            K,
            slack,
        )

        cost = (
            float(st["distance_km"])
            +
            2.0
            * float(
                st["nominal_tardiness_min"]
            )
        )

        canonical.append(
            (
                float(cost),
                int(ri),
                int(pos),
            )
        )

    # Exact canonical tuple ordering:
    # cost -> route index -> insertion position.
    canonical.sort()

    return canonical



def randomized_regret2_repair_fast(
    routes,
    removed,
    d,
    rng,
    K=6,
    slack=0.15,
    customer_rank_power=6.0,
):
    """
    Exact-algorithm acceleration of the frozen V3 repair.

    Unchanged algorithmic choices:
      - hard 2D capacity constraints;
      - every feasible insertion position considered;
      - objective = total distance + 2 * total nominal tardiness;
      - best insertion position retained for each customer;
      - regret-2 customer ranking;
      - same rank-biased stochastic customer selection;
      - same customer_rank_power;
      - exactly one rng.random() per repair iteration.

    Acceleration:
      - pandas arrays extracted only once;
      - route loads cached;
      - capacity checked incrementally;
      - only affected route is re-evaluated;
      - no full-solution copy for every possible insertion.
    """

    result = cp(routes)
    left = list(map(int, removed))

    a = _arrays(d)

    w = a["w"]
    v = a["v"]

    cw, cv = canonical_capacities(
        d,
        K,
        slack,
    )

    # Cache metrics for current partial solution.
    route_dist = []
    route_tard = []
    route_w = []
    route_v = []

    for route in result:

        rd, rt, rw, rv = (
            _route_metrics(
                route,
                a,
            )
        )

        route_dist.append(rd)
        route_tard.append(rt)
        route_w.append(rw)
        route_v.append(rv)

    while left:

        # Current whole-solution totals.
        total_dist = float(
            sum(route_dist)
        )

        total_tard = float(
            sum(route_tard)
        )

        customer_candidates = []

        for customer in left:

            customer_w = float(
                w[customer - 1]
            )

            customer_v = float(
                v[customer - 1]
            )

            insertions = []

            for ri, route in enumerate(result):

                # Exact logical equivalent of the old full feasibility
                # check because all other routes are already feasible.
                if (
                    route_w[ri]
                    + customer_w
                    >
                    cw + 1e-9
                ):
                    continue

                if (
                    route_v[ri]
                    + customer_v
                    >
                    cv + 1e-9
                ):
                    continue

                old_rd = route_dist[ri]
                old_rt = route_tard[ri]

                for pos in range(
                    1,
                    len(route),
                ):

                    (
                        new_rd,
                        new_rt,
                        _,
                        _,
                    ) = _metrics_after_insertion(
                        route,
                        pos,
                        customer,
                        a,
                    )

                    # Same whole-solution objective used by V3:
                    #
                    # deterministic_stats(candidate)["distance_km"]
                    # + 2 * nominal_tardiness
                    #
                    # Only one route changed.
                    candidate_dist = (
                        total_dist
                        - old_rd
                        + new_rd
                    )

                    candidate_tard = (
                        total_tard
                        - old_rt
                        + new_rt
                    )

                    cost = (
                        candidate_dist
                        +
                        2.0
                        * candidate_tard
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

            # ------------------------------------------------
            # Exact canonical resolution of first/second place
            # ------------------------------------------------
            #
            # Fast arithmetic evaluates all insertion positions.
            # Canonical deterministic_stats() is used only for
            # candidates close enough to affect the two lowest
            # insertion costs. This reproduces the floating-point
            # ranking of frozen V3 while retaining the acceleration.
            #
            canonical_top = _canonicalize_top_insertions(
                result,
                customer,
                insertions,
                d,
                K,
                slack,
            )

            if not canonical_top:
                continue

            best_cost = (
                canonical_top[0][0]
            )

            if len(canonical_top) >= 2:

                second_cost = (
                    canonical_top[1][0]
                )

                regret = (
                    second_cost
                    - best_cost
                )

            else:
                regret = 0.0

            customer_candidates.append(
                (
                    float(regret),
                    int(customer),
                    canonical_top[0],
                )
            )

        if not customer_candidates:

            raise RuntimeError(
                "No capacity-feasible insertion."
            )

        # Exact V3 ordering.
        customer_candidates.sort(
            key=lambda z: z[0],
            reverse=True,
        )

        # IMPORTANT:
        # Preserve exactly one random draw and the same formula.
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

        # Perform the selected insertion.
        result[ri].insert(
            pos,
            customer,
        )

        left.remove(customer)

        # Only this route changed: update its cached metrics.
        (
            rd,
            rt,
            rw,
            rv,
        ) = _route_metrics(
            result[ri],
            a,
        )

        route_dist[ri] = rd
        route_tard[ri] = rt
        route_w[ri] = rw
        route_v[ri] = rv

    return result


# ============================================================
# FAST fair move
# ============================================================

def fair_move_fast(
    routes,
    d,
    operator,
    q,
    rng,
    K=6,
    slack=0.15,
):
    """
    Same destroy operators as frozen V3.
    Only the repair implementation is accelerated.
    """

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

        candidate = (
            randomized_regret2_repair_fast(
                partial,
                removed,
                d,
                rng,
                K=K,
                slack=slack,
            )
        )

    except RuntimeError:

        return original

    # Preserve canonical final gate.
    if not feasible(
        candidate,
        d,
        K,
        slack,
    ):
        return original

    return candidate


def propose_distinct_move_fast(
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
    Exact counterpart of frozen V3 propose_distinct_move().
    """

    original = cp(routes)

    for _ in range(max_attempts):

        candidate = fair_move_fast(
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
