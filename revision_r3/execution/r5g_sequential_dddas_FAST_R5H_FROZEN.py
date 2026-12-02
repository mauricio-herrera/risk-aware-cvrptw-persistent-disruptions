from __future__ import annotations

from dataclasses import dataclass

import heapq
import itertools
import numpy as np

from revision_pipeline.stochastic import (
    omi,
    multiplier,
)

from r5_sequential_core_FROZEN_R5B import (
    canonical_routes,
    observed_events,
    realized_path_hash,
)

from r5_conditional_scenarios_FROZEN_R5D import (
    generate_conditional_bank,
)

from r5_conditional_suffix_objective_R5F6_FAST_STOCHASTIC_BOUNDED import (
    run_alns_cvar_suffix,
    evaluate_suffix_bank,
    residual_score,
)

import hashlib
import time


@dataclass
class VehicleState:

    vehicle_id: int
    route: list[int]

    current_node: int = 0
    next_pos: int = 1

    service_start_time: float = 0.0
    finished: bool = False


@dataclass
class EpisodeState:

    armed: bool = True
    active_episode: int | None = None
    episodes_opened: int = 0


def _derive_seed(
    master_seed,
    episode_id,
    vehicle_id,
    attempt_index,
    stream,
):
    """
    Deterministic seed derivation using only causal identifiers.

    stream:
      1 = conditional ScenarioBank
      2 = ALNS
    """

    ss = np.random.SeedSequence(
        [
            int(master_seed),
            int(episode_id),
            int(vehicle_id),
            int(attempt_index),
            int(stream),
        ]
    )

    return int(
        ss.generate_state(
            1,
            dtype=np.uint32,
        )[0]
    )


def _remaining_customers(
    state,
):
    return [
        int(x)
        for x
        in state.route[
            state.next_pos:
        ]
        if int(x) != 0
    ]



def _sequence_hash(values):
    h = hashlib.sha256()

    arr = np.asarray(
        list(map(int, values)),
        dtype=np.int64,
    )

    h.update(
        np.asarray(
            arr.shape,
            dtype=np.int64,
        ).tobytes()
    )

    h.update(
        arr.tobytes(
            order="C"
        )
    )

    return h.hexdigest()


def replay_sequential_dddas(
    routes,
    d,
    scenario,
    hawkes,
    coupling,
    *,
    replanning=False,
    scenario_cfg=None,
    trigger_omi=0.55,
    minimum_remaining_customers=2,
    conditional_search_scenarios=100,
    recourse_master_seed=505701,
):
    """
    Whole-day event-driven fleet execution.

    When replanning=False this function MUST reproduce
    r5_sequential_core_FROZEN_R5B.replay_static_sequential()
    exactly.

    When replanning=True:
      - decision epochs are arc departures;
      - OMI uses events strictly before departure;
      - executed prefixes are immutable;
      - customer-to-vehicle assignment is immutable;
      - at most one recourse attempt per vehicle per
        high-OMI episode;
      - the realized future is never supplied to the
        conditional optimizer.
    """

    if replanning and scenario_cfg is None:

        raise ValueError(
            "scenario_cfg is required when replanning=True."
        )

    routes = canonical_routes(
        routes
    )

    original_routes = canonical_routes(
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

    # ========================================================
    # Structural checks
    # ========================================================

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
            route=list(route),
        )

        for k, route
        in enumerate(routes)
    ]

    # ========================================================
    # Global event queue
    # ========================================================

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

    # ========================================================
    # Scientific metrics
    # ========================================================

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

    # ========================================================
    # Online information state
    #
    # IMPORTANT:
    # an OD latent base-TT becomes observed only when the
    # corresponding ARRIVAL event is actually processed.
    # ========================================================

    observed_base_tt = {}

    # ========================================================
    # DDDAS episode state
    # ========================================================

    episode = EpisodeState()

    attempts_by_episode = {}

    attempt_counter = 0

    replan_rows = []
    episode_rows = []

    # ========================================================
    # Event loop
    # ========================================================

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

            departure = float(
                event_time
            )

            prev = int(
                state.current_node
            )

            # ------------------------------------------------
            # Exact causal filtration.
            # ------------------------------------------------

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

            # =================================================
            # OPTIONAL DDDAS RECOURSE HOOK
            # =================================================

            if replanning:

                # ---------------------------------------------
                # Episode re-arm.
                # ---------------------------------------------

                if (
                    current_omi
                    <
                    float(trigger_omi)
                ):

                    if not episode.armed:

                        episode_rows.append({
                            "event":
                                "rearm",

                            "time":
                                departure,

                            "vehicle_id":
                                int(vehicle_id),

                            "omi":
                                float(current_omi),

                            "closed_episode":
                                (
                                    None
                                    if episode.active_episode
                                    is None
                                    else
                                    int(
                                        episode.active_episode
                                    )
                                ),
                        })

                    episode.armed = True
                    episode.active_episode = None

                # ---------------------------------------------
                # Open a new high-memory episode.
                # ---------------------------------------------

                else:

                    if episode.armed:

                        episode.episodes_opened += 1

                        episode.active_episode = (
                            episode.episodes_opened
                        )

                        episode.armed = False

                        attempts_by_episode[
                            episode.active_episode
                        ] = set()

                        episode_rows.append({
                            "event":
                                "open",

                            "time":
                                departure,

                            "vehicle_id":
                                int(vehicle_id),

                            "omi":
                                float(current_omi),

                            "episode_id":
                                int(
                                    episode.active_episode
                                ),
                        })

                    active = (
                        episode.active_episode
                    )

                    if active is not None:

                        attempted = (
                            attempts_by_episode[
                                active
                            ]
                        )

                        remaining = (
                            _remaining_customers(
                                state
                            )
                        )

                        eligible = (
                            vehicle_id
                            not in attempted
                            and
                            len(remaining)
                            >=
                            int(
                                minimum_remaining_customers
                            )
                        )

                        if eligible:

                            # Mark immediately:
                            # maximum one attempt per vehicle
                            # in this episode, regardless of
                            # whether a route change is found.
                            attempted.add(
                                vehicle_id
                            )

                            attempt_counter += 1

                            # ---------------------------------
                            # Residual route at causal epoch.
                            # ---------------------------------

                            incumbent_residual = (
                                [
                                    int(
                                        state.current_node
                                    )
                                ]
                                +
                                [
                                    int(x)
                                    for x
                                    in state.route[
                                        state.next_pos:
                                    ]
                                ]
                            )

                            original_remaining = sorted(
                                incumbent_residual[
                                    1:-1
                                ]
                            )

                            # ---------------------------------
                            # Conditional forecast seeds.
                            # ---------------------------------

                            bank_seed = _derive_seed(
                                recourse_master_seed,
                                active,
                                vehicle_id,
                                attempt_counter,
                                1,
                            )

                            alns_seed = _derive_seed(
                                recourse_master_seed,
                                active,
                                vehicle_id,
                                attempt_counter,
                                2,
                            )

                            # ---------------------------------
                            # Conditional ScenarioBank.
                            #
                            # Inputs contain only:
                            #   - Hawkes prefix < departure
                            #   - base-TT values whose arrivals
                            #     were already processed.
                            # ---------------------------------

                            conditional_bank = (
                                generate_conditional_bank(
                                    d,
                                    hawkes,
                                    scenario_cfg,
                                    int(
                                        conditional_search_scenarios
                                    ),
                                    bank_seed,
                                    t0=departure,
                                    observed_events=prefix,
                                    observed_base_tt=dict(
                                        observed_base_tt
                                    ),
                                )
                            )

                            # ---------------------------------
                            # Audit incumbent under the SAME
                            # conditional search bank.
                            # ---------------------------------

                            incumbent_risk = (
                                evaluate_suffix_bank(
                                    incumbent_residual,
                                    departure,
                                    d,
                                    conditional_bank,
                                    coupling,
                                )
                            )

                            incumbent_score = (
                                residual_score(
                                    incumbent_residual,
                                    departure,
                                    d,
                                    incumbent_risk,
                                )
                            )

                            immutable_prefix_before = [
                                int(x)
                                for x in
                                state.route[
                                    :state.next_pos
                                ]
                            ]

                            prefix_hash_before = (
                                _sequence_hash(
                                    immutable_prefix_before
                                )
                            )

                            next_node_before = int(
                                incumbent_residual[1]
                            )

                            # ---------------------------------
                            # Local residual ALNS-CVaR.
                            # ---------------------------------

                            recourse_start = (
                                time.perf_counter()
                            )

                            result = (
                                run_alns_cvar_suffix(
                                    incumbent_residual,
                                    departure,
                                    d,
                                    conditional_bank,
                                    coupling,
                                    alns_seed,
                                )
                            )

                            recourse_runtime_s = (
                                time.perf_counter()
                                -
                                recourse_start
                            )

                            candidate_residual = [
                                int(x)
                                for x
                                in result[
                                    "route"
                                ]
                            ]

                            # ---------------------------------
                            # Structural gates.
                            # ---------------------------------

                            if (
                                candidate_residual[0]
                                !=
                                state.current_node
                            ):

                                raise RuntimeError(
                                    "DDDAS changed current node."
                                )

                            if (
                                candidate_residual[-1]
                                !=
                                0
                            ):

                                raise RuntimeError(
                                    "DDDAS changed final depot."
                                )

                            if (
                                sorted(
                                    candidate_residual[
                                        1:-1
                                    ]
                                )
                                !=
                                original_remaining
                            ):

                                raise RuntimeError(
                                    "DDDAS changed customer assignment."
                                )

                            route_changed = (
                                candidate_residual
                                !=
                                incumbent_residual
                            )

                            if route_changed:

                                immutable_prefix = (
                                    state.route[
                                        :state.next_pos
                                    ]
                                )

                                state.route = (
                                    [
                                        int(x)
                                        for x
                                        in immutable_prefix
                                    ]
                                    +
                                    candidate_residual[
                                        1:
                                    ]
                                )

                            immutable_prefix_after = [
                                int(x)
                                for x in
                                state.route[
                                    :state.next_pos
                                ]
                            ]

                            prefix_hash_after = (
                                _sequence_hash(
                                    immutable_prefix_after
                                )
                            )

                            if (
                                prefix_hash_after
                                !=
                                prefix_hash_before
                            ):
                                raise RuntimeError(
                                    "Executed prefix changed "
                                    "during recourse."
                                )

                            next_node_after = int(
                                state.route[
                                    state.next_pos
                                ]
                            )

                            replan_rows.append({
                                "attempt_index":
                                    int(
                                        attempt_counter
                                    ),

                                "episode_id":
                                    int(active),

                                "vehicle_id":
                                    int(vehicle_id),

                                "departure_time":
                                    departure,

                                "omi":
                                    float(current_omi),

                                "remaining_customers":
                                    int(
                                        len(
                                            original_remaining
                                        )
                                    ),

                                "observed_event_count":
                                    int(
                                        prefix.size
                                    ),

                                "observed_completed_od_arcs":
                                    int(
                                        len(
                                            observed_base_tt
                                        )
                                    ),

                                "bank_seed":
                                    int(
                                        bank_seed
                                    ),

                                "alns_seed":
                                    int(
                                        alns_seed
                                    ),

                                "evaluated_candidates":
                                    int(
                                        result[
                                            "evaluated_candidates"
                                        ]
                                    ),

                                "scenario_evals":
                                    int(
                                        result[
                                            "scenario_evals"
                                        ]
                                    ),

                                "operator_decisions":
                                    int(
                                        result[
                                            "operator_decisions"
                                        ]
                                    ),

                                "null_proposals":
                                    int(
                                        result[
                                            "null_proposals"
                                        ]
                                    ),

                                "route_changed":
                                    int(
                                        route_changed
                                    ),

                                "next_node_before":
                                    int(
                                        next_node_before
                                    ),

                                "next_node_after":
                                    int(
                                        next_node_after
                                    ),

                                "incumbent_suffix":
                                    " ".join(
                                        map(
                                            str,
                                            incumbent_residual,
                                        )
                                    ),

                                "selected_suffix":
                                    " ".join(
                                        map(
                                            str,
                                            candidate_residual,
                                        )
                                    ),

                                "prefix_hash_before":
                                    prefix_hash_before,

                                "prefix_hash_after":
                                    prefix_hash_after,

                                "incumbent_search_score":
                                    float(
                                        incumbent_score
                                    ),

                                "selected_search_score":
                                    float(
                                        result[
                                            "best_score"
                                        ]
                                    ),

                                "search_gain":
                                    float(
                                        incumbent_score
                                        -
                                        result[
                                            "best_score"
                                        ]
                                    ),

                                "recourse_runtime_s":
                                    float(
                                        recourse_runtime_s
                                    ),

                                "best_score":
                                    float(
                                        result[
                                            "best_score"
                                        ]
                                    ),
                            })

            # =================================================
            # Select next arc AFTER any possible route update.
            # =================================================

            prev = int(
                state.current_node
            )

            node = int(
                state.route[
                    state.next_pos
                ]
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

            # ------------------------------------------------
            # Leakage audit.
            # ------------------------------------------------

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
                        "Future/equal-time Hawkes leakage."
                    )

            else:

                max_visible_event = None

            # Same independent R5-B semantic check.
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

            # IMPORTANT:
            # keep R5-B arc-log schema unchanged.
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
                    int(
                        prefix.size
                    ),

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

                        # Carries no future information:
                        # these values belong to the arc
                        # currently being executed.
                        "base_tt_min":
                            base_tt,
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

            # ------------------------------------------------
            # Reveal the completed arc's latent base TT NOW.
            # ------------------------------------------------

            i = int(
                payload[
                    "from_node"
                ]
            )

            j = int(
                payload[
                    "to_node"
                ]
            )

            value = float(
                payload[
                    "base_tt_min"
                ]
            )

            key = (
                i,
                j,
            )

            if key in observed_base_tt:

                if not np.isclose(
                    observed_base_tt[key],
                    value,
                    rtol=0.0,
                    atol=1e-12,
                ):

                    raise RuntimeError(
                        "Observed OD base-TT inconsistency."
                    )

            observed_base_tt[
                key
            ] = value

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
            # Next causal departure epoch.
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
                f"Unknown event type: {event_type}"
            )

    # ========================================================
    # Integrity
    # ========================================================

    if not all(
        state.finished
        for state in states
    ):

        raise RuntimeError(
            "Not all vehicles finished."
        )

    # Customer assignment must remain globally identical.
    for original, state in zip(
        original_routes,
        states,
    ):

        a = sorted(
            int(x)
            for x in original
            if int(x) != 0
        )

        b = sorted(
            int(x)
            for x in state.route
            if int(x) != 0
        )

        if a != b:

            raise RuntimeError(
                "Final vehicle assignment differs "
                "from original assignment."
            )

    ex = np.asarray(
        exposures,
        dtype=float,
    )

    result = {
        # ----------------------------------------------------
        # Exact R5-B scientific result schema.
        # ----------------------------------------------------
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

        # ----------------------------------------------------
        # R5-G additions.
        # ----------------------------------------------------
        "replanning_enabled":
            bool(
                replanning
            ),

        "episodes_opened":
            int(
                episode.episodes_opened
            )
            if replanning
            else 0,

        "replan_attempts":
            int(
                attempt_counter
            )
            if replanning
            else 0,

        "route_changes":
            int(
                sum(
                    int(
                        row[
                            "route_changed"
                        ]
                    )
                    for row
                    in replan_rows
                )
            ),

        "replan_log":
            replan_rows,

        "episode_log":
            episode_rows,

        "final_routes":
            [
                [
                    int(x)
                    for x
                    in state.route
                ]
                for state
                in states
            ],

        "observed_completed_od_arcs_final":
            int(
                len(
                    observed_base_tt
                )
            ),
    }

    return result
