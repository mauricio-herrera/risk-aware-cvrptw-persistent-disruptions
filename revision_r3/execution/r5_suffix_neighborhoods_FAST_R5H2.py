from __future__ import annotations

import math
import numpy as np


DESTROY_FRAC_MIN = 0.10
DESTROY_FRAC_MAX = 0.15

DESTROY_RANK_POWER = 3.0
REPAIR_RANK_POWER = 6.0

MAX_DISTINCT_ATTEMPTS = 5


# ============================================================
# R5-H FAST DATA CACHE
# ============================================================
#
# The DayData object is immutable during a routing run.
# The frozen implementation repeatedly converted pandas
# Series to NumPy arrays inside the innermost regret-repair
# loops.  We materialize the identical arrays once per DayData
# object.  No RNG or routing semantics are changed.
#
_STATIC_ARRAY_CACHE = {}


def _static_order_arrays(d):

    key = id(d)

    cached = _STATIC_ARRAY_CACHE.get(
        key
    )

    if (
        cached is None
        or
        cached[0] is not d
    ):

        eat = (
            d.orders.eat_min
            .to_numpy(float)
        )

        lat = (
            d.orders.lat_min
            .to_numpy(float)
        )

        service = (
            d.orders.service_time_min
            .to_numpy(float)
        )

        cached = (
            d,
            eat,
            lat,
            service,
        )

        _STATIC_ARRAY_CACHE[
            key
        ] = cached

    return (
        cached[1],
        cached[2],
        cached[3],
    )



def cp_route(route):
    return [int(x) for x in route]


def residual_customers(route):
    """
    route = [current_node, ..., 0]

    The first node is frozen current position.
    The final depot is frozen.
    """
    if len(route) < 2:
        raise ValueError("Residual route too short.")

    if int(route[-1]) != 0:
        raise ValueError("Residual route must end at depot 0.")

    return [
        int(x)
        for x in route[1:-1]
    ]


def sample_q(n_customers, rng):
    """
    Exact R3 destroy-fraction semantics,
    applied to the active residual problem size.
    """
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
                frac * int(n_customers)
            )
        ),
    )


def rank_pick(items, q, rng, power=3.0):

    pool = list(items)
    chosen = []

    q = min(
        int(q),
        len(pool),
    )

    while pool and len(chosen) < q:

        u = float(
            rng.random()
        )

        idx = int(
            np.floor(
                (u ** power)
                *
                len(pool)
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


def nominal_suffix_metrics(
    route,
    d,
    departure_time,
):
    """
    Deterministic residual analogue of the canonical evaluator.

    First node is the current node whose service has already
    completed. departure_time is absolute.
    """

    route = cp_route(route)

    if route[-1] != 0:
        raise ValueError(
            "Residual route must end at depot."
        )

    eat, lat, service = (
        _static_order_arrays(
            d
        )
    )

    t = float(
        departure_time
    )

    prev = int(
        route[0]
    )

    distance = 0.0
    tardiness = 0.0

    for raw in route[1:]:

        node = int(raw)

        t += float(
            d.time_mode[
                prev,
                node,
            ]
        )

        distance += float(
            d.distance_km[
                prev,
                node,
            ]
        )

        if node != 0:

            t = max(
                t,
                float(
                    eat[
                        node - 1
                    ]
                ),
            )

            tardiness += max(
                0.0,
                t
                -
                float(
                    lat[
                        node - 1
                    ]
                ),
            )

            t += float(
                service[
                    node - 1
                ]
            )

        prev = node

    return {
        "distance_km":
            float(distance),

        "nominal_tardiness_min":
            float(tardiness),
    }


def repair_cost(
    route,
    d,
    departure_time,
):
    st = nominal_suffix_metrics(
        route,
        d,
        departure_time,
    )

    return float(
        st["distance_km"]
        +
        2.0
        *
        st[
            "nominal_tardiness_min"
        ]
    )


def remove_random(
    route,
    q,
    d,
    rng,
):

    r = cp_route(route)

    pool = residual_customers(
        r
    )

    if not pool:
        return r, []

    q = min(
        int(q),
        len(pool),
    )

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

    S = set(
        removed
    )

    partial = (
        [r[0]]
        +
        [
            x
            for x in r[1:-1]
            if x not in S
        ]
        +
        [0]
    )

    return partial, removed


def remove_worst(
    route,
    q,
    d,
    rng,
):

    r = cp_route(route)

    ranked = []

    for k in range(
        1,
        len(r) - 1,
    ):

        a = int(
            r[k - 1]
        )

        x = int(
            r[k]
        )

        b = int(
            r[k + 1]
        )

        saving = (
            float(
                d.distance_km[
                    a,
                    x,
                ]
            )
            +
            float(
                d.distance_km[
                    x,
                    b,
                ]
            )
            -
            float(
                d.distance_km[
                    a,
                    b,
                ]
            )
        )

        ranked.append(
            (
                float(saving),
                x,
            )
        )

    ranked.sort(
        key=lambda z:
            z[0],
        reverse=True,
    )

    ordered = [
        x
        for _, x
        in ranked
    ]

    removed = rank_pick(
        ordered,
        q,
        rng,
        power=DESTROY_RANK_POWER,
    )

    S = set(
        removed
    )

    partial = (
        [r[0]]
        +
        [
            x
            for x in r[1:-1]
            if x not in S
        ]
        +
        [0]
    )

    return partial, removed


def remove_shaw(
    route,
    q,
    d,
    rng,
):

    r = cp_route(route)

    pool = residual_customers(
        r
    )

    if not pool:
        return r, []

    eat, lat, _ = (
        _static_order_arrays(
            d
        )
    )

    seed = int(
        rng.choice(
            pool
        )
    )

    def relatedness(x):

        x = int(x)

        return (
            float(
                d.distance_km[
                    seed,
                    x,
                ]
            )
            +
            0.02
            *
            (
                abs(
                    eat[
                        seed - 1
                    ]
                    -
                    eat[
                        x - 1
                    ]
                )
                +
                abs(
                    lat[
                        seed - 1
                    ]
                    -
                    lat[
                        x - 1
                    ]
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
        power=DESTROY_RANK_POWER,
    )

    S = set(
        removed
    )

    partial = (
        [r[0]]
        +
        [
            x
            for x in r[1:-1]
            if x not in S
        ]
        +
        [0]
    )

    return partial, removed


def _prefix_states_for_insertions(
    result,
    departure_time,
    time_mode,
    distance_km,
    eat,
    lat,
    service,
):
    """
    Exact deterministic states immediately before each
    admissible insertion position.

    State at position pos reproduces the frozen evaluator
    after processing result[1:pos].
    """

    n = len(result)

    states = [
        None
        for _ in range(n)
    ]

    t = float(
        departure_time
    )

    prev = int(
        result[0]
    )

    distance = 0.0
    tardiness = 0.0

    if n > 1:
        states[1] = (
            t,
            distance,
            tardiness,
            prev,
        )

    for pos in range(
        2,
        n,
    ):

        node = int(
            result[
                pos - 1
            ]
        )

        t += float(
            time_mode[
                prev,
                node,
            ]
        )

        distance += float(
            distance_km[
                prev,
                node,
            ]
        )

        if node != 0:

            t = max(
                t,
                float(
                    eat[
                        node - 1
                    ]
                ),
            )

            tardiness += max(
                0.0,
                t
                -
                float(
                    lat[
                        node - 1
                    ]
                ),
            )

            t += float(
                service[
                    node - 1
                ]
            )

        prev = node

        states[pos] = (
            t,
            distance,
            tardiness,
            prev,
        )

    return states


def _repair_cost_for_insertion(
    result,
    customer,
    pos,
    prefix_states,
    time_mode,
    distance_km,
    eat,
    lat,
    service,
):
    """
    Exact repair_cost for

        result[:pos] + [customer] + result[pos:]

    without constructing or replaying the unchanged prefix.
    """

    (
        t,
        distance,
        tardiness,
        prev,
    ) = prefix_states[pos]

    node = int(
        customer
    )

    # Inserted customer.
    t += float(
        time_mode[
            prev,
            node,
        ]
    )

    distance += float(
        distance_km[
            prev,
            node,
        ]
    )

    if node != 0:

        t = max(
            t,
            float(
                eat[
                    node - 1
                ]
            ),
        )

        tardiness += max(
            0.0,
            t
            -
            float(
                lat[
                    node - 1
                ]
            ),
        )

        t += float(
            service[
                node - 1
            ]
        )

    prev = node

    # Replay only the suffix changed by the insertion.
    for raw in result[pos:]:

        node = int(
            raw
        )

        t += float(
            time_mode[
                prev,
                node,
            ]
        )

        distance += float(
            distance_km[
                prev,
                node,
            ]
        )

        if node != 0:

            t = max(
                t,
                float(
                    eat[
                        node - 1
                    ]
                ),
            )

            tardiness += max(
                0.0,
                t
                -
                float(
                    lat[
                        node - 1
                    ]
                ),
            )

            t += float(
                service[
                    node - 1
                ]
            )

        prev = node

    return float(
        distance
        +
        2.0
        *
        tardiness
    )


def randomized_regret2_repair(
    route,
    removed,
    d,
    departure_time,
    rng,
):
    """
    Exact accelerated counterpart of frozen R5-F repair.

    RNG semantics:
    - no RNG is used during insertion-cost evaluation;
    - exactly one rng.random() remains per repair iteration.

    Ranking semantics:
    - insertion ranking remains (cost, position);
    - customer ranking remains (-regret, customer id).
    """

    result = cp_route(
        route
    )

    left = list(
        map(
            int,
            removed,
        )
    )

    eat, lat, service = (
        _static_order_arrays(
            d
        )
    )

    time_mode = d.time_mode
    distance_km = d.distance_km

    while left:

        prefix_states = (
            _prefix_states_for_insertions(
                result,
                departure_time,
                time_mode,
                distance_km,
                eat,
                lat,
                service,
            )
        )

        candidates = []

        for customer in left:

            best_first = None
            best_second = None

            for pos in range(
                1,
                len(result),
            ):

                value = (
                    _repair_cost_for_insertion(
                        result,
                        customer,
                        pos,
                        prefix_states,
                        time_mode,
                        distance_km,
                        eat,
                        lat,
                        service,
                    )
                )

                item = (
                    float(value),
                    int(pos),
                )

                # Exact counterpart of insertions.sort().
                if (
                    best_first is None
                    or
                    item < best_first
                ):

                    best_second = (
                        best_first
                    )

                    best_first = item

                elif (
                    best_second is None
                    or
                    item < best_second
                ):

                    best_second = item

            if best_first is None:
                continue

            best_cost = float(
                best_first[0]
            )

            best_pos = int(
                best_first[1]
            )

            if best_second is not None:

                regret = (
                    float(
                        best_second[0]
                    )
                    -
                    best_cost
                )

            else:
                regret = 0.0

            candidates.append(
                (
                    float(regret),
                    int(customer),
                    best_pos,
                    best_cost,
                )
            )

        if not candidates:

            raise RuntimeError(
                "Residual regret-2 "
                "repair has no candidate."
            )

        # IDENTICAL frozen ordering.
        candidates.sort(
            key=lambda z: (
                -z[0],
                z[1],
            )
        )

        # EXACTLY one random draw per repair iteration.
        u = float(
            rng.random()
        )

        idx = int(
            np.floor(
                (u ** REPAIR_RANK_POWER)
                *
                len(candidates)
            )
        )

        idx = min(
            idx,
            len(candidates) - 1,
        )

        (
            _,
            customer,
            best_pos,
            _,
        ) = candidates[idx]

        result.insert(
            int(best_pos),
            int(customer),
        )

        left.remove(
            int(customer)
        )

    return result


def fair_move(
    route,
    d,
    operator,
    q,
    departure_time,
    rng,
):

    original = cp_route(
        route
    )

    if operator == 0:

        partial, removed = (
            remove_random(
                route,
                q,
                d,
                rng,
            )
        )

    elif operator == 1:

        partial, removed = (
            remove_worst(
                route,
                q,
                d,
                rng,
            )
        )

    elif operator == 2:

        partial, removed = (
            remove_shaw(
                route,
                q,
                d,
                rng,
            )
        )

    else:

        raise ValueError(
            "operator must be 0, 1, or 2."
        )

    repaired = (
        randomized_regret2_repair(
            partial,
            removed,
            d,
            departure_time,
            rng,
        )
    )

    # Structural invariant.
    if (
        repaired[0]
        !=
        original[0]
    ):
        raise RuntimeError(
            "Current node changed."
        )

    if repaired[-1] != 0:
        raise RuntimeError(
            "Final depot changed."
        )

    if sorted(
        repaired[1:-1]
    ) != sorted(
        original[1:-1]
    ):

        raise RuntimeError(
            "Residual customer set changed."
        )

    return repaired


def propose_distinct_move(
    route,
    d,
    operator,
    q,
    departure_time,
    rng,
    max_attempts=MAX_DISTINCT_ATTEMPTS,
):

    original = cp_route(
        route
    )

    for _ in range(
        int(max_attempts)
    ):

        candidate = fair_move(
            original,
            d,
            operator,
            q,
            departure_time,
            rng,
        )

        if candidate != original:
            return candidate

    return original
