from __future__ import annotations

from dataclasses import dataclass
import hashlib
import heapq
import itertools

import numpy as np

from revision_pipeline.stochastic import (
    omi,
    multiplier,
)


# ============================================================
# R5 SEQUENTIAL EXECUTION CORE
#
# Semantics inherited exactly from simulate_corrected():
#
# - every vehicle starts at depot at t=0
# - OMI / disruption multiplier evaluated at ARC DEPARTURE
# - travel time fixed when the arc is started
# - waiting allowed at destination
# - tardiness measured at effective service start
# - service occurs before departure on the next arc
# - Hawkes events visible at t are strictly events < t
#
# No replanning is implemented here yet.
# This module first establishes exact static-replay equivalence.
# ============================================================


@dataclass
class VehicleState:
    vehicle_id: int
    route: list[int]

    current_node: int = 0
    next_pos: int = 1

    service_start_time: float = 0.0

    finished: bool = False


def canonical_routes(routes):

    return [
        [int(x) for x in route]
        for route in routes
    ]


def realized_path_hash(scenario) -> str:
    """
    Hash the complete realized environment:
      - realized Hawkes event times
      - realized PERT base travel-time matrix

    Static and DDDAS will later be required to carry
    exactly the same hash in paired execution.
    """

    h = hashlib.sha256()

    events = np.asarray(
        scenario.events,
        dtype=np.float64,
    )

    base = np.asarray(
        scenario.base_tt_min,
        dtype=np.float64,
    )

    h.update(
        np.asarray(
            events.shape,
            dtype=np.int64,
        ).tobytes()
    )

    h.update(
        events.tobytes(
            order="C"
        )
    )

    h.update(
        np.asarray(
            base.shape,
            dtype=np.int64,
        ).tobytes()
    )

    h.update(
        base.tobytes(
            order="C"
        )
    )

    return h.hexdigest()


def observed_events(
    realized_events,
    t,
):
    """
    Causal observation filtration matching the canonical
    implementation exactly: event_time < t.
    """

    e = np.asarray(
        realized_events,
        dtype=float,
    )

    return e[e < float(t)]


def causal_omi(
    realized_events,
    t,
    hawkes,
):
    """
    OMI computed ONLY from the observed event prefix.
    """

    prefix = observed_events(
        realized_events,
        t,
    )

    return omi(
        prefix,
        float(t),
        hawkes,
    )


def causal_multiplier(
    realized_events,
    t,
    hawkes,
    coupling,
):
    """
    Travel multiplier computed ONLY from the observed
    event prefix.
    """

    prefix = observed_events(
        realized_events,
        t,
    )

    return multiplier(
        prefix,
        float(t),
        hawkes,
        coupling,
    )


def replay_static_sequential(
    routes,
    d,
    scenario,
    hawkes,
    coupling,
):
    """
    Event-driven replay of a fixed set of routes.

    This function MUST reproduce simulate_corrected()
    before any R5 replanning functionality is enabled.

    Events are globally ordered across vehicles, but vehicles
    remain independent because the disruption process is
    exogenous and common to the fleet.
    """

    routes = canonical_routes(
        routes
    )

    o = d.orders

    eat = (
        o.eat_min
        .to_numpy(float)
    )

    lat = (
        o.lat_min
        .to_numpy(float)
    )

    service = (
        o.service_time_min
        .to_numpy(float)
    )

    # --------------------------------------------------------
    # Route structural checks
    # --------------------------------------------------------

    for route in routes:

        if len(route) < 2:

            raise ValueError(
                "Every route must contain start/end depot."
            )

        if (
            int(route[0]) != 0
            or
            int(route[-1]) != 0
        ):

            raise ValueError(
                "Every route must start and end at depot 0."
            )

    states = [
        VehicleState(
            vehicle_id=k,
            route=route,
        )
        for k, route
        in enumerate(routes)
    ]

    # --------------------------------------------------------
    # Global event queue
    #
    # tuple:
    #   (time, sequence_number, event_type, vehicle_id, payload)
    #
    # sequence number makes equal-time ordering deterministic.
    # --------------------------------------------------------

    queue = []

    serial = itertools.count()

    for state in states:

        heapq.heappush(
            queue,
            (
                0.0,
                next(serial),
                "departure",
                state.vehicle_id,
                None,
            )
        )

    total_tard = 0.0
    total_dist = 0.0

    max_tard = 0.0

    late = 0
    served = 0

    exposures = []

    arc_rows = []
    service_rows = []

    all_events = np.asarray(
        scenario.events,
        dtype=float,
    )

    # --------------------------------------------------------
    # Event loop
    # --------------------------------------------------------

    while queue:

        (
            event_time,
            _,
            event_type,
            vehicle_id,
            payload,
        ) = heapq.heappop(
            queue
        )

        state = states[
            vehicle_id
        ]

        # ====================================================
        # DEPARTURE
        # ====================================================

        if event_type == "departure":

            if state.finished:
                continue

            if state.next_pos >= len(
                state.route
            ):
                raise RuntimeError(
                    "Vehicle departure with no remaining arc."
                )

            prev = int(
                state.current_node
            )

            node = int(
                state.route[
                    state.next_pos
                ]
            )

            departure = float(
                event_time
            )

            # Explicit causal filtration.
            prefix = observed_events(
                all_events,
                departure,
            )

            current_omi = omi(
                prefix,
                departure,
                hawkes,
            )

            current_multiplier = (
                multiplier(
                    prefix,
                    departure,
                    hawkes,
                    coupling,
                )
            )

            base_tt = float(
                scenario.base_tt_min[
                    prev,
                    node,
                ]
            )

            travel = (
                base_tt
                *
                current_multiplier
            )

            arrival = (
                departure
                +
                travel
            )

            distance = float(
                d.distance_km[
                    prev,
                    node,
                ]
            )

            total_dist += distance

            exposures.append(
                current_omi
            )

            # Leakage audit information.
            if prefix.size:

                max_visible_event = float(
                    prefix.max()
                )

                if not (
                    max_visible_event
                    <
                    departure
                ):

                    raise RuntimeError(
                        "Future/equal-time event leakage."
                    )

            else:
                max_visible_event = None

            # Independent semantic check:
            # prefix-based OMI must equal canonical full-path
            # OMI because canonical memory() itself filters < t.
            full_path_omi = omi(
                all_events,
                departure,
                hawkes,
            )

            omi_delta = abs(
                current_omi
                -
                full_path_omi
            )

            if omi_delta > 1e-12:

                raise RuntimeError(
                    "Causal-prefix OMI disagrees "
                    "with canonical OMI."
                )

            arc_index = len(
                arc_rows
            )

            arc_rows.append({
                "arc_index":
                    int(arc_index),

                "vehicle_id":
                    int(vehicle_id),

                "from_node":
                    prev,

                "to_node":
                    node,

                "departure_time":
                    departure,

                "observed_event_count":
                    int(prefix.size),

                "max_visible_event_time":
                    max_visible_event,

                "total_realized_event_count":
                    int(
                        all_events.size
                    ),

                "omi":
                    float(
                        current_omi
                    ),

                "full_path_omi_check":
                    float(
                        full_path_omi
                    ),

                "omi_semantic_delta":
                    float(
                        omi_delta
                    ),

                "multiplier":
                    float(
                        current_multiplier
                    ),

                "base_tt_min":
                    base_tt,

                "travel_time_min":
                    float(
                        travel
                    ),

                "arrival_time":
                    float(
                        arrival
                    ),

                "distance_km":
                    distance,
            })

            heapq.heappush(
                queue,
                (
                    arrival,
                    next(serial),
                    "arrival",
                    vehicle_id,
                    {
                        "from_node":
                            prev,

                        "to_node":
                            node,

                        "arc_index":
                            arc_index,
                    },
                )
            )

        # ====================================================
        # ARRIVAL
        # ====================================================

        elif event_type == "arrival":

            node = int(
                payload[
                    "to_node"
                ]
            )

            arrival = float(
                event_time
            )

            state.current_node = node
            state.next_pos += 1

            if node != 0:

                served += 1

                service_start = max(
                    arrival,
                    float(
                        eat[
                            node - 1
                        ]
                    ),
                )

                tard = max(
                    0.0,
                    service_start
                    -
                    float(
                        lat[
                            node - 1
                        ]
                    ),
                )

                total_tard += tard

                max_tard = max(
                    max_tard,
                    tard,
                )

                if tard > 1e-9:
                    late += 1

                service_rows.append({
                    "vehicle_id":
                        int(
                            vehicle_id
                        ),

                    "node":
                        node,

                    "arrival_time":
                        arrival,

                    "service_start_time":
                        float(
                            service_start
                        ),

                    "wait_min":
                        float(
                            service_start
                            -
                            arrival
                        ),

                    "tardiness_min":
                        float(
                            tard
                        ),
                })

                state.service_start_time = float(
                    service_start
                )

            else:

                service_start = arrival

                state.service_start_time = float(
                    service_start
                )

            # ------------------------------------------------
            # End of route?
            # ------------------------------------------------

            if state.next_pos >= len(
                state.route
            ):

                state.finished = True
                continue

            # ------------------------------------------------
            # Next causal decision/departure epoch.
            #
            # At a customer:
            #   wait/service has completed before next departure.
            #
            # At depot:
            #   no service time.
            # ------------------------------------------------

            departure = (
                service_start
                if node == 0
                else
                service_start
                +
                float(
                    service[
                        node - 1
                    ]
                )
            )

            heapq.heappush(
                queue,
                (
                    float(
                        departure
                    ),
                    next(serial),
                    "departure",
                    vehicle_id,
                    None,
                )
            )

        else:

            raise RuntimeError(
                f"Unknown event type: "
                f"{event_type}"
            )

    # --------------------------------------------------------
    # Final integrity checks
    # --------------------------------------------------------

    if not all(
        state.finished
        for state in states
    ):

        raise RuntimeError(
            "Not all vehicles finished."
        )

    ex = np.asarray(
        exposures,
        dtype=float,
    )

    result = {
        "tardiness":
            float(
                total_tard
            ),

        "distance":
            float(
                total_dist
            ),

        "on_time":
            float(
                1.0
                -
                late
                /
                max(
                    served,
                    1,
                )
            ),

        "max_tardiness":
            float(
                max_tard
            ),

        "omi_exposure_mean":
            float(
                ex.mean()
            )
            if ex.size
            else 0.0,

        "omi_exposure_max":
            float(
                ex.max()
            )
            if ex.size
            else 0.0,

        "served":
            int(
                served
            ),

        "late":
            int(
                late
            ),

        "n_arcs":
            int(
                len(
                    arc_rows
                )
            ),

        "realized_path_hash":
            realized_path_hash(
                scenario
            ),

        "arc_log":
            arc_rows,

        "service_log":
            service_rows,
    }

    return result
