from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ortools.constraint_solver import (
    pywrapcp,
    routing_enums_pb2,
)

import run_r3_rewardfix_val5_FROZEN_R3 as base

from revision_pipeline.config import (
    ScalingConfig,
)

from revision_pipeline.data import (
    load_day_data,
    characterize_day,
)

from revision_pipeline.objective import (
    capacities,
)

from revision_pipeline.routing import (
    integerization_audit,
)

from run_r4e0b_initial_solution_freeze import (
    canonical_routes,
    save_routes,
    audit_customer_coverage,
    audit_capacity_integerized,
    audit_nominal_route,
)


# ============================================================
# R4-E0c — UNIFORM CROSS-DAY INITIALIZER FREEZE
# ============================================================

DAYS = tuple(range(1, 10))

K = 6
CAPACITY_SLACK = 0.15
TIME_LIMIT_S = 30

# Fixed BEFORE cross-day stochastic results.
# First feasible strategy wins.
STRATEGIES = (
    "LOCAL_CHEAPEST_INSERTION",
    "PATH_MOST_CONSTRAINED_ARC",
    "SAVINGS",
    "GLOBAL_CHEAPEST_ARC",
    "PATH_CHEAPEST_ARC",
)

LEGACY_DAY1_ROUTE = (
    Path("R2A_V5_OUTPUT")
    /
    "routes"
    /
    "OR-Tools.json"
)


def solve_with_strategy(
    d,
    scaling,
    strategy_name,
):

    n = d.n_nodes
    o = d.orders

    manager = (
        pywrapcp.RoutingIndexManager(
            n,
            K,
            0,
        )
    )

    routing = (
        pywrapcp.RoutingModel(
            manager
        )
    )

    # --------------------------------------------------------
    # Integerized deterministic distance/time
    # --------------------------------------------------------

    dist = np.rint(
        d.distance_km
        *
        scaling.distance_units_per_km
    ).astype(
        np.int64
    )

    tt = np.rint(
        d.time_mode
        *
        scaling.time_units_per_minute
    ).astype(
        np.int64
    )

    service = np.rint(
        o.service_time_min
        .to_numpy(float)
        *
        scaling.time_units_per_minute
    ).astype(
        np.int64
    )

    eat = np.rint(
        o.eat_min
        .to_numpy(float)
        *
        scaling.time_units_per_minute
    ).astype(
        np.int64
    )

    lat = np.rint(
        o.lat_min
        .to_numpy(float)
        *
        scaling.time_units_per_minute
    ).astype(
        np.int64
    )

    def distance_cb(
        from_index,
        to_index,
    ):

        i = manager.IndexToNode(
            from_index
        )

        j = manager.IndexToNode(
            to_index
        )

        return int(
            dist[i, j]
        )

    distance_idx = (
        routing.RegisterTransitCallback(
            distance_cb
        )
    )

    routing.SetArcCostEvaluatorOfAllVehicles(
        distance_idx
    )

    # --------------------------------------------------------
    # Time dimension
    # --------------------------------------------------------

    def time_cb(
        from_index,
        to_index,
    ):

        i = manager.IndexToNode(
            from_index
        )

        j = manager.IndexToNode(
            to_index
        )

        return int(
            tt[i, j]
            +
            (
                0
                if i == 0
                else
                service[i - 1]
            )
        )

    time_idx = (
        routing.RegisterTransitCallback(
            time_cb
        )
    )

    H = int(
        lat.max()
        +
        180
        *
        scaling.time_units_per_minute
    )

    routing.AddDimension(
        time_idx,
        H,
        H,
        False,
        "Time",
    )

    time_dimension = (
        routing.GetDimensionOrDie(
            "Time"
        )
    )

    for k in range(K):

        time_dimension.CumulVar(
            routing.Start(k)
        ).SetRange(
            0,
            H,
        )

    for node in range(
        1,
        n,
    ):

        time_dimension.CumulVar(
            manager.NodeToIndex(
                node
            )
        ).SetRange(
            int(
                eat[node - 1]
            ),
            int(
                lat[node - 1]
            ),
        )

    # --------------------------------------------------------
    # Two-dimensional capacity
    # --------------------------------------------------------

    cw, cv = capacities(
        d,
        K,
        CAPACITY_SLACK,
    )

    weight_units = np.rint(
        o.load_kg
        .to_numpy(float)
        *
        scaling.weight_units_per_kg
    ).astype(
        np.int64
    )

    volume_units = np.rint(
        o.vol_m3
        .to_numpy(float)
        *
        scaling.volume_units_per_m3
    ).astype(
        np.int64
    )

    cap_weight = int(
        round(
            cw
            *
            scaling.weight_units_per_kg
        )
    )

    cap_volume = int(
        round(
            cv
            *
            scaling.volume_units_per_m3
        )
    )

    def weight_cb(index):

        node = manager.IndexToNode(
            index
        )

        return (
            0
            if node == 0
            else
            int(
                weight_units[
                    node - 1
                ]
            )
        )

    def volume_cb(index):

        node = manager.IndexToNode(
            index
        )

        return (
            0
            if node == 0
            else
            int(
                volume_units[
                    node - 1
                ]
            )
        )

    weight_idx = (
        routing.RegisterUnaryTransitCallback(
            weight_cb
        )
    )

    volume_idx = (
        routing.RegisterUnaryTransitCallback(
            volume_cb
        )
    )

    routing.AddDimensionWithVehicleCapacity(
        weight_idx,
        0,
        [
            cap_weight
        ] * K,
        True,
        "Weight",
    )

    routing.AddDimensionWithVehicleCapacity(
        volume_idx,
        0,
        [
            cap_volume
        ] * K,
        True,
        "Volume",
    )

    # --------------------------------------------------------
    # Frozen search configuration
    # --------------------------------------------------------

    params = (
        pywrapcp
        .DefaultRoutingSearchParameters()
    )

    params.first_solution_strategy = (
        getattr(
            routing_enums_pb2
            .FirstSolutionStrategy,
            strategy_name,
        )
    )

    params.local_search_metaheuristic = (
        routing_enums_pb2
        .LocalSearchMetaheuristic
        .GUIDED_LOCAL_SEARCH
    )

    params.time_limit.FromSeconds(
        TIME_LIMIT_S
    )

    t0 = time.perf_counter()

    solution = (
        routing.SolveWithParameters(
            params
        )
    )

    runtime = (
        time.perf_counter()
        -
        t0
    )

    if solution is None:

        return {
            "found":
                False,

            "strategy":
                strategy_name,

            "runtime_s":
                float(runtime),

            "routes":
                None,
        }

    routes = []

    for k in range(K):

        index = routing.Start(k)

        route = [0]

        while not routing.IsEnd(
            index
        ):

            node = (
                manager.IndexToNode(
                    index
                )
            )

            if node:

                route.append(
                    int(node)
                )

            index = solution.Value(
                routing.NextVar(
                    index
                )
            )

        route.append(0)

        routes.append(
            route
        )

    return {
        "found":
            True,

        "strategy":
            strategy_name,

        "runtime_s":
            float(runtime),

        "routes":
            canonical_routes(
                routes
            ),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        required=True,
    )

    parser.add_argument(
        "--out",
        default=(
            "R4E_CROSSDAY_INITIAL_SOLUTIONS"
        ),
    )

    args = parser.parse_args()

    out = Path(
        args.out
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    scaling = ScalingConfig()

    if not LEGACY_DAY1_ROUTE.exists():

        raise FileNotFoundError(
            LEGACY_DAY1_ROUTE
        )

    legacy_day1 = (
        canonical_routes(
            json.loads(
                LEGACY_DAY1_ROUTE
                .read_text()
            )
        )
    )

    summary_rows = []

    overall_pass = True

    print(
        "================================================"
    )

    print(
        "R4-E0c UNIFORM CROSS-DAY INITIALIZER FREEZE"
    )

    print(
        "================================================"
    )

    print(
        f"K                     : {K}"
    )

    print(
        f"Capacity slack        : "
        f"{CAPACITY_SLACK}"
    )

    print(
        f"Time / strategy       : "
        f"{TIME_LIMIT_S}s"
    )

    print(
        "Strategy fallback order:"
    )

    for i, strategy in enumerate(
        STRATEGIES,
        start=1,
    ):

        print(
            f"  {i}. {strategy}"
        )

    # ========================================================
    # Days 1-9
    # ========================================================

    for day in DAYS:

        print()

        print(
            "------------------------------------------------"
        )

        print(
            f"DAY {day}"
        )

        print(
            "------------------------------------------------"
        )

        d = load_day_data(
            args.data_root,
            day,
        )

        characterization = (
            characterize_day(
                d
            )
        )

        int_audit = (
            integerization_audit(
                d,
                scaling,
                K=K,
                slack=CAPACITY_SLACK,
            )
        )

        integerization_pass = (
            int_audit[
                "zero_positive_weight_after_scaling"
            ]
            ==
            0
            and
            int_audit[
                "zero_positive_volume_after_scaling"
            ]
            ==
            0
        )

        attempts = []
        selected = None

        for rank, strategy in enumerate(
            STRATEGIES,
            start=1,
        ):

            print(
                f"Trying {strategy} "
                f"({TIME_LIMIT_S}s)..."
            )

            result = (
                solve_with_strategy(
                    d,
                    scaling,
                    strategy,
                )
            )

            attempts.append({
                "rank":
                    rank,

                "strategy":
                    strategy,

                "found":
                    bool(
                        result[
                            "found"
                        ]
                    ),

                "runtime_s":
                    float(
                        result[
                            "runtime_s"
                        ]
                    ),
            })

            print(
                f"  found="
                f"{result['found']} "
                f"runtime="
                f"{result['runtime_s']:.3f}s"
            )

            if result["found"]:

                selected = result

                selected[
                    "strategy_rank"
                ] = rank

                # FIRST feasible result.
                # No comparison of route distances
                # across strategies.
                break

        if selected is None:

            raise RuntimeError(
                f"No feasible initializer "
                f"for Day {day} under "
                f"pre-specified portfolio."
            )

        routes = (
            selected[
                "routes"
            ]
        )

        # ====================================================
        # Independent audits
        # ====================================================

        coverage = (
            audit_customer_coverage(
                routes,
                d.n_nodes,
            )
        )

        vehicle_count_pass = (
            len(routes)
            ==
            K
        )

        capacity = (
            audit_capacity_integerized(
                routes,
                d,
                scaling,
                int_audit,
            )
        )

        nominal = (
            audit_nominal_route(
                routes,
                d,
            )
        )

        feasible_helper = (
            base.feasible(
                routes,
                d,
                K,
                CAPACITY_SLACK,
            )
        )

        det = (
            base.deterministic_stats(
                routes,
                d,
                K,
                CAPACITY_SLACK,
            )
        )

        distance_delta = abs(
            float(
                nominal[
                    "distance_km"
                ]
            )
            -
            float(
                det[
                    "distance_km"
                ]
            )
        )

        tard_delta = abs(
            float(
                nominal[
                    "nominal_tardiness_min"
                ]
            )
            -
            float(
                det[
                    "nominal_tardiness_min"
                ]
            )
        )

        evaluator_pass = (
            distance_delta
            <=
            1e-9
            and
            tard_delta
            <=
            1e-9
        )

        day_pass = bool(
            integerization_pass
            and
            coverage[
                "route_structure_ok"
            ]
            and
            coverage[
                "customers_exactly_once"
            ]
            and
            vehicle_count_pass
            and
            capacity[
                "pass"
            ]
            and
            nominal[
                "pass"
            ]
            and
            feasible_helper
            and
            evaluator_pass
        )

        overall_pass &= (
            day_pass
        )

        # ====================================================
        # Day 1 legacy comparison is diagnostic ONLY.
        # No requirement of equality.
        # ====================================================

        day1_same_as_legacy = None

        day1_legacy_distance = None

        if day == 1:

            day1_same_as_legacy = (
                routes
                ==
                legacy_day1
            )

            legacy_det = (
                base.deterministic_stats(
                    legacy_day1,
                    d,
                    K,
                    CAPACITY_SLACK,
                )
            )

            day1_legacy_distance = float(
                legacy_det[
                    "distance_km"
                ]
            )

        # ====================================================
        # Save
        # ====================================================

        day_dir = (
            out
            /
            f"day_{day:02d}"
        )

        day_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        save_routes(
            day_dir
            /
            "OR-Tools.json",
            routes,
        )

        audit = {
            "stage":
                (
                    "R4-E0c uniform cross-day "
                    "initializer freeze"
                ),

            "day":
                day,

            "K":
                K,

            "capacity_slack":
                CAPACITY_SLACK,

            "time_limit_per_strategy_s":
                TIME_LIMIT_S,

            "strategy_order":
                list(
                    STRATEGIES
                ),

            "selection_rule":
                (
                    "First feasible strategy "
                    "in pre-specified order; "
                    "no distance-based selection."
                ),

            "attempts":
                attempts,

            "selected_strategy":
                selected[
                    "strategy"
                ],

            "selected_strategy_rank":
                int(
                    selected[
                        "strategy_rank"
                    ]
                ),

            "selected_runtime_s":
                float(
                    selected[
                        "runtime_s"
                    ]
                ),

            "characterization":
                characterization,

            "integerization_audit":
                int_audit,

            "integerization_pass":
                bool(
                    integerization_pass
                ),

            "coverage":
                coverage,

            "vehicle_count_pass":
                bool(
                    vehicle_count_pass
                ),

            "capacity":
                capacity,

            "nominal":
                nominal,

            "feasible_helper":
                bool(
                    feasible_helper
                ),

            "canonical_deterministic_stats":
                {
                    k:
                        float(v)
                    for k, v
                    in det.items()
                },

            "evaluator_agreement": {
                "distance_delta":
                    float(
                        distance_delta
                    ),

                "tardiness_delta":
                    float(
                        tard_delta
                    ),

                "pass":
                    bool(
                        evaluator_pass
                    ),
            },

            "day1_legacy_comparison":
                (
                    {
                        "same_route":
                            bool(
                                day1_same_as_legacy
                            ),

                        "legacy_distance_km":
                            day1_legacy_distance,

                        "crossday_distance_km":
                            float(
                                det[
                                    "distance_km"
                                ]
                            ),
                    }
                    if day == 1
                    else None
                ),

            "overall_pass":
                bool(
                    day_pass
                ),
        }

        (
            day_dir
            /
            "audit.json"
        ).write_text(
            json.dumps(
                audit,
                indent=2,
            )
        )

        summary_rows.append({
            "day":
                day,

            "n_customers":
                int(
                    d.n_nodes
                    -
                    1
                ),

            "regularized_fraction":
                float(
                    characterization[
                        "regularized_fraction"
                    ]
                ),

            "selected_strategy":
                selected[
                    "strategy"
                ],

            "strategy_rank":
                int(
                    selected[
                        "strategy_rank"
                    ]
                ),

            "runtime_s":
                float(
                    selected[
                        "runtime_s"
                    ]
                ),

            "distance_km":
                float(
                    det[
                        "distance_km"
                    ]
                ),

            "nominal_tardiness_min":
                float(
                    det[
                        "nominal_tardiness_min"
                    ]
                ),

            "max_weight_utilization":
                float(
                    capacity[
                        "max_weight_utilization"
                    ]
                ),

            "max_volume_utilization":
                float(
                    capacity[
                        "max_volume_utilization"
                    ]
                ),

            "integerization_pass":
                bool(
                    integerization_pass
                ),

            "coverage_pass":
                bool(
                    coverage[
                        "customers_exactly_once"
                    ]
                ),

            "capacity_pass":
                bool(
                    capacity[
                        "pass"
                    ]
                ),

            "time_window_pass":
                bool(
                    nominal[
                        "pass"
                    ]
                ),

            "evaluator_pass":
                bool(
                    evaluator_pass
                ),

            "day1_same_as_legacy":
                (
                    day1_same_as_legacy
                    if day == 1
                    else np.nan
                ),

            "overall_pass":
                bool(
                    day_pass
                ),
        })

        print(
            f"selected strategy       : "
            f"{selected['strategy']}"
        )

        print(
            f"strategy rank           : "
            f"{selected['strategy_rank']}"
        )

        print(
            f"distance                : "
            f"{det['distance_km']:.6f} km"
        )

        print(
            f"nominal tardiness       : "
            f"{det['nominal_tardiness_min']:.12f}"
        )

        print(
            f"max weight utilization  : "
            f"{capacity['max_weight_utilization']:.6f}"
        )

        print(
            f"max volume utilization  : "
            f"{capacity['max_volume_utilization']:.6f}"
        )

        print(
            f"integerization          : "
            f"{'PASS' if integerization_pass else 'FAIL'}"
        )

        print(
            f"coverage                : "
            f"{'PASS' if coverage['customers_exactly_once'] else 'FAIL'}"
        )

        print(
            f"capacity                : "
            f"{'PASS' if capacity['pass'] else 'FAIL'}"
        )

        print(
            f"time windows             : "
            f"{'PASS' if nominal['pass'] else 'FAIL'}"
        )

        print(
            f"evaluator agreement     : "
            f"{'PASS' if evaluator_pass else 'FAIL'}"
        )

        if day == 1:

            print(
                f"same as R3/V5 Day1      : "
                f"{day1_same_as_legacy}"
            )

            print(
                f"legacy Day1 distance    : "
                f"{day1_legacy_distance:.6f}"
            )

        print(
            f"DAY {day}               : "
            f"{'PASS' if day_pass else 'FAIL'}"
        )

        if not day_pass:

            raise RuntimeError(
                f"Day {day} audit failed."
            )

    # ========================================================
    # Global report
    # ========================================================

    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(
        out
        /
        "R4E_CROSSDAY_INITIAL_SOLUTIONS_SUMMARY.csv",
        index=False,
    )

    all_primary = bool(
        (
            summary[
                "strategy_rank"
            ]
            ==
            1
        ).all()
    )

    report = {
        "stage":
            (
                "R4-E0c uniform cross-day "
                "initializer freeze"
            ),

        "days":
            list(
                DAYS
            ),

        "K":
            K,

        "capacity_slack":
            CAPACITY_SLACK,

        "time_limit_per_strategy_s":
            TIME_LIMIT_S,

        "strategy_order":
            list(
                STRATEGIES
            ),

        "selection_rule":
            (
                "First feasible strategy in "
                "pre-specified order; no selection "
                "based on distance."
            ),

        "all_days_primary_strategy":
            all_primary,

        "all_days_pass":
            bool(
                summary[
                    "overall_pass"
                ].all()
            ),

        "overall_pass":
            bool(
                overall_pass
            ),
    }

    (
        out
        /
        "R4E_CROSSDAY_INITIAL_SOLUTIONS_REPORT.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
        )
    )

    print()
    print(
        "================================================"
    )

    print(
        "R4-E0c CROSS-DAY INITIALIZER FREEZE:",
        "PASS"
        if overall_pass
        else "FAIL",
    )

    print(
        "================================================"
    )

    print(
        "All days used primary "
        "LOCAL_CHEAPEST_INSERTION:",
        all_primary,
    )

    print()

    print(
        summary[
            [
                "day",
                "n_customers",
                "selected_strategy",
                "strategy_rank",
                "distance_km",
                "nominal_tardiness_min",
                "max_weight_utilization",
                "max_volume_utilization",
                "runtime_s",
                "overall_pass",
            ]
        ].to_string(
            index=False
        )
    )

    if not overall_pass:

        raise SystemExit(1)


if __name__ == "__main__":
    main()
