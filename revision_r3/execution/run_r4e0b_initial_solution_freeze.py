from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

import run_r3_rewardfix_val5_FROZEN_R3 as base

from revision_pipeline.config import ScalingConfig

from revision_pipeline.data import (
    load_day_data,
    characterize_day,
)

from revision_pipeline.routing import (
    solve_ortools,
    integerization_audit,
)


# ============================================================
# R4-E0b — INITIAL-SOLUTION FREEZE, DAYS 1-9
# ============================================================

DAYS = tuple(range(1, 10))

K = 6
CAPACITY_SLACK = 0.15
ORTOOLS_TIME_LIMIT_S = 30

DAY1_FROZEN_ROUTE = (
    Path("R2A_V5_OUTPUT")
    /
    "routes"
    /
    "OR-Tools.json"
)


def canonical_routes(routes):
    return [
        [int(x) for x in route]
        for route in routes
    ]


def save_routes(path, routes):

    path.write_text(
        json.dumps(
            canonical_routes(routes),
            indent=2,
        )
    )


def audit_customer_coverage(
    routes,
    n_nodes,
):
    """
    Customers 1,...,n_nodes-1 must appear exactly once.
    Depot 0 may appear only as route start/end.
    """

    expected = list(
        range(1, n_nodes)
    )

    observed = []

    route_structure_ok = True

    for route in routes:

        if len(route) < 2:
            route_structure_ok = False
            continue

        if (
            int(route[0]) != 0
            or
            int(route[-1]) != 0
        ):
            route_structure_ok = False

        # No internal depot visits.
        if any(
            int(x) == 0
            for x in route[1:-1]
        ):
            route_structure_ok = False

        observed.extend(
            int(x)
            for x in route[1:-1]
        )

    counts = Counter(
        observed
    )

    duplicate_customers = sorted(
        customer
        for customer, count
        in counts.items()
        if count > 1
    )

    missing_customers = sorted(
        set(expected)
        -
        set(observed)
    )

    invalid_nodes = sorted(
        x
        for x in set(observed)
        if x < 1
        or
        x >= n_nodes
    )

    exactly_once = (
        len(observed)
        ==
        len(expected)
        and
        len(duplicate_customers)
        ==
        0
        and
        len(missing_customers)
        ==
        0
        and
        len(invalid_nodes)
        ==
        0
    )

    return {
        "route_structure_ok":
            bool(route_structure_ok),

        "customers_expected":
            len(expected),

        "customers_observed":
            len(observed),

        "customers_exactly_once":
            bool(exactly_once),

        "duplicate_customers":
            duplicate_customers,

        "missing_customers":
            missing_customers,

        "invalid_nodes":
            invalid_nodes,
    }


def audit_capacity_integerized(
    routes,
    d,
    scaling,
    int_audit,
):

    o = d.orders

    weight_units = np.rint(
        o.load_kg.to_numpy(float)
        *
        scaling.weight_units_per_kg
    ).astype(np.int64)

    volume_units = np.rint(
        o.vol_m3.to_numpy(float)
        *
        scaling.volume_units_per_m3
    ).astype(np.int64)

    cap_w = int(
        int_audit[
            "capacity_weight_units"
        ]
    )

    cap_v = int(
        int_audit[
            "capacity_volume_units"
        ]
    )

    rows = []

    all_ok = True

    max_w_util = 0.0
    max_v_util = 0.0

    for vehicle, route in enumerate(
        routes
    ):

        customers = [
            int(x)
            for x in route
            if int(x) != 0
        ]

        w = int(
            sum(
                int(
                    weight_units[
                        customer - 1
                    ]
                )
                for customer
                in customers
            )
        )

        v = int(
            sum(
                int(
                    volume_units[
                        customer - 1
                    ]
                )
                for customer
                in customers
            )
        )

        w_util = (
            w / cap_w
            if cap_w > 0
            else np.inf
        )

        v_util = (
            v / cap_v
            if cap_v > 0
            else np.inf
        )

        ok = (
            w <= cap_w
            and
            v <= cap_v
        )

        all_ok &= ok

        max_w_util = max(
            max_w_util,
            float(w_util),
        )

        max_v_util = max(
            max_v_util,
            float(v_util),
        )

        rows.append({
            "vehicle":
                vehicle,

            "customers":
                len(customers),

            "weight_units":
                w,

            "weight_capacity_units":
                cap_w,

            "weight_utilization":
                float(w_util),

            "volume_units":
                v,

            "volume_capacity_units":
                cap_v,

            "volume_utilization":
                float(v_util),

            "capacity_pass":
                bool(ok),
        })

    return {
        "pass":
            bool(all_ok),

        "max_weight_utilization":
            float(max_w_util),

        "max_volume_utilization":
            float(max_v_util),

        "routes":
            rows,
    }


def audit_nominal_route(
    routes,
    d,
):
    """
    Floating-point nominal simulation matching the corrected
    departure convention used in R2/R3:

    departure = arrival/wait completion + service at previous
    customer.

    Starting every vehicle at time zero is sufficient because
    waiting is allowed.
    """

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

    total_tard = 0.0
    max_tard = 0.0
    total_distance = 0.0

    route_rows = []

    for vehicle, route in enumerate(
        routes
    ):

        t = 0.0
        prev = 0

        route_tard = 0.0
        route_max_tard = 0.0
        route_dist = 0.0

        for node_raw in route[1:]:

            node = int(
                node_raw
            )

            departure = (
                t
                if prev == 0
                else
                t
                +
                float(
                    service[
                        prev - 1
                    ]
                )
            )

            travel = float(
                d.time_mode[
                    prev,
                    node,
                ]
            )

            t = (
                departure
                +
                travel
            )

            route_dist += float(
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

                tard = max(
                    0.0,
                    t
                    -
                    float(
                        lat[
                            node - 1
                        ]
                    ),
                )

                route_tard += tard

                route_max_tard = max(
                    route_max_tard,
                    tard,
                )

            prev = node

        total_tard += (
            route_tard
        )

        max_tard = max(
            max_tard,
            route_max_tard,
        )

        total_distance += (
            route_dist
        )

        route_rows.append({
            "vehicle":
                vehicle,

            "distance_km":
                float(route_dist),

            "nominal_tardiness_min":
                float(route_tard),

            "max_nominal_tardiness_min":
                float(route_max_tard),
        })

    # Allow only numerical-scale residuals.
    pass_tw = (
        max_tard <= 1e-9
    )

    return {
        "pass":
            bool(pass_tw),

        "distance_km":
            float(total_distance),

        "nominal_tardiness_min":
            float(total_tard),

        "max_nominal_tardiness_min":
            float(max_tard),

        "routes":
            route_rows,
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
            "R4E_INITIAL_SOLUTIONS"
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

    if not DAY1_FROZEN_ROUTE.exists():
        raise FileNotFoundError(
            DAY1_FROZEN_ROUTE
        )

    frozen_day1 = canonical_routes(
        json.loads(
            DAY1_FROZEN_ROUTE.read_text()
        )
    )

    scaling = ScalingConfig()

    summary_rows = []

    overall_pass = True

    print(
        "================================================"
    )
    print(
        "R4-E0b INITIAL-SOLUTION FREEZE — DAYS 1-9"
    )
    print(
        "================================================"
    )

    print(
        f"K                     : {K}"
    )

    print(
        f"Capacity slack        : {CAPACITY_SLACK}"
    )

    print(
        f"OR-Tools time limit   : "
        f"{ORTOOLS_TIME_LIMIT_S}s"
    )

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

        # ====================================================
        # Day 1: exact frozen R2A-V5 route.
        # Days 2-9: solve once on canonical machine.
        # ====================================================

        if day == 1:

            routes = canonical_routes(
                frozen_day1
            )

            solve_runtime = 0.0

            solution_source = (
                "R2A_V5 frozen OR-Tools"
            )

            day1_exact = (
                routes
                ==
                frozen_day1
            )

            solver_stats = (
                base.deterministic_stats(
                    routes,
                    d,
                    K,
                    CAPACITY_SLACK,
                )
            )

        else:

            t0 = time.perf_counter()

            routes, solver_stats = (
                solve_ortools(
                    d,
                    scaling,
                    K=K,
                    slack=CAPACITY_SLACK,
                    time_limit_s=(
                        ORTOOLS_TIME_LIMIT_S
                    ),
                )
            )

            solve_runtime = (
                time.perf_counter()
                -
                t0
            )

            routes = canonical_routes(
                routes
            )

            solution_source = (
                "R4-E0b canonical-machine "
                "OR-Tools"
            )

            day1_exact = True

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
            len(routes) == K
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

        # Existing frozen feasibility helper as an
        # additional independent structural check.
        frozen_feasible = (
            base.feasible(
                routes,
                d,
                K,
                CAPACITY_SLACK,
            )
        )

        # Compare our nominal-distance calculation against
        # the canonical deterministic evaluator.
        canonical_det = (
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
                canonical_det[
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
                canonical_det[
                    "nominal_tardiness_min"
                ]
            )
        )

        evaluator_agreement = (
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
            frozen_feasible
            and
            evaluator_agreement
            and
            day1_exact
        )

        overall_pass &= (
            day_pass
        )

        day_dir = (
            out
            /
            f"day_{day:02d}"
        )

        day_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        route_file = (
            day_dir
            /
            "OR-Tools.json"
        )

        save_routes(
            route_file,
            routes,
        )

        audit = {
            "stage":
                "R4-E0b initial-solution freeze",

            "day":
                day,

            "solution_source":
                solution_source,

            "K":
                K,

            "capacity_slack":
                CAPACITY_SLACK,

            "ortools_time_limit_s":
                ORTOOLS_TIME_LIMIT_S,

            "solver_runtime_s":
                float(
                    solve_runtime
                ),

            "n_nodes":
                int(
                    d.n_nodes
                ),

            "n_customers":
                int(
                    d.n_nodes - 1
                ),

            "characterization":
                characterization,

            "integerization_audit":
                int_audit,

            "integerization_pass":
                bool(
                    integerization_pass
                ),

            "customer_coverage":
                coverage,

            "vehicle_count":
                len(routes),

            "vehicle_count_pass":
                bool(
                    vehicle_count_pass
                ),

            "capacity_audit":
                capacity,

            "nominal_route_audit":
                nominal,

            "frozen_feasible_helper":
                bool(
                    frozen_feasible
                ),

            "canonical_deterministic_stats":
                {
                    k:
                        float(v)
                        if isinstance(
                            v,
                            (
                                float,
                                np.floating,
                                int,
                                np.integer,
                            ),
                        )
                        else
                        v
                    for k, v
                    in canonical_det.items()
                },

            "evaluator_agreement": {
                "distance_abs_delta":
                    float(
                        distance_delta
                    ),

                "nominal_tardiness_abs_delta":
                    float(
                        tard_delta
                    ),

                "pass":
                    bool(
                        evaluator_agreement
                    ),
            },

            "day1_exact_v5_route":
                bool(
                    day1_exact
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
                    d.n_nodes - 1
                ),

            "regularized_arcs":
                int(
                    characterization[
                        "regularized_arcs"
                    ]
                ),

            "regularized_fraction":
                float(
                    characterization[
                        "regularized_fraction"
                    ]
                ),

            "horizon_min":
                float(
                    d.orders.lat_min.max()
                    +
                    60.0
                ),

            "total_weight_kg":
                float(
                    characterization[
                        "total_weight_kg"
                    ]
                ),

            "total_volume_m3":
                float(
                    characterization[
                        "total_volume_m3"
                    ]
                ),

            "solution_source":
                solution_source,

            "solver_runtime_s":
                float(
                    solve_runtime
                ),

            "n_routes":
                len(routes),

            "distance_km":
                float(
                    canonical_det[
                        "distance_km"
                    ]
                ),

            "nominal_tardiness_min":
                float(
                    canonical_det[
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

            "zero_positive_weight_after_scaling":
                int(
                    int_audit[
                        "zero_positive_weight_after_scaling"
                    ]
                ),

            "zero_positive_volume_after_scaling":
                int(
                    int_audit[
                        "zero_positive_volume_after_scaling"
                    ]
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

            "evaluator_agreement_pass":
                bool(
                    evaluator_agreement
                ),

            "day1_exact_v5_route":
                bool(
                    day1_exact
                ),

            "overall_pass":
                bool(
                    day_pass
                ),
        })

        print(
            f"customers               : "
            f"{d.n_nodes - 1}"
        )

        print(
            f"regularized fraction    : "
            f"{characterization['regularized_fraction']:.6f}"
        )

        print(
            f"source                  : "
            f"{solution_source}"
        )

        print(
            f"solver runtime           : "
            f"{solve_runtime:.3f}s"
        )

        print(
            f"distance                 : "
            f"{canonical_det['distance_km']:.6f} km"
        )

        print(
            f"nominal tardiness        : "
            f"{canonical_det['nominal_tardiness_min']:.12f}"
        )

        print(
            f"max weight utilization   : "
            f"{capacity['max_weight_utilization']:.6f}"
        )

        print(
            f"max volume utilization   : "
            f"{capacity['max_volume_utilization']:.6f}"
        )

        print(
            f"integerization           : "
            f"{'PASS' if integerization_pass else 'FAIL'}"
        )

        print(
            f"coverage                 : "
            f"{'PASS' if coverage['customers_exactly_once'] else 'FAIL'}"
        )

        print(
            f"capacity                 : "
            f"{'PASS' if capacity['pass'] else 'FAIL'}"
        )

        print(
            f"time windows              : "
            f"{'PASS' if nominal['pass'] else 'FAIL'}"
        )

        print(
            f"frozen feasible helper   : "
            f"{'PASS' if frozen_feasible else 'FAIL'}"
        )

        print(
            f"evaluator agreement      : "
            f"{'PASS' if evaluator_agreement else 'FAIL'}"
        )

        if day == 1:

            print(
                f"exact V5 route           : "
                f"{'PASS' if day1_exact else 'FAIL'}"
            )

        print(
            f"DAY {day}                : "
            f"{'PASS' if day_pass else 'FAIL'}"
        )

        if not day_pass:
            raise RuntimeError(
                f"R4-E0b audit failed "
                f"for Day {day}."
            )

    # ========================================================
    # Global summary
    # ========================================================

    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(
        out
        /
        "R4E_INITIAL_SOLUTIONS_SUMMARY.csv",
        index=False,
    )

    report = {
        "stage":
            "R4-E0b initial-solution freeze Days 1-9",

        "days":
            list(DAYS),

        "K":
            K,

        "capacity_slack":
            CAPACITY_SLACK,

        "ortools_time_limit_s":
            ORTOOLS_TIME_LIMIT_S,

        "day1_rule":
            (
                "Day 1 reuses exact frozen R2A-V5 "
                "OR-Tools route; it is not reoptimized."
            ),

        "days2_9_rule":
            (
                "Days 2-9 solved once with canonical "
                "OR-Tools configuration and then frozen."
            ),

        "all_integerization_pass":
            bool(
                summary[
                    "zero_positive_weight_after_scaling"
                ].eq(0).all()
                and
                summary[
                    "zero_positive_volume_after_scaling"
                ].eq(0).all()
            ),

        "all_coverage_pass":
            bool(
                summary[
                    "coverage_pass"
                ].all()
            ),

        "all_capacity_pass":
            bool(
                summary[
                    "capacity_pass"
                ].all()
            ),

        "all_time_window_pass":
            bool(
                summary[
                    "time_window_pass"
                ].all()
            ),

        "all_evaluator_agreement_pass":
            bool(
                summary[
                    "evaluator_agreement_pass"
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
        "R4E_INITIAL_SOLUTIONS_REPORT.json"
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
        "R4-E0b INITIAL-SOLUTION FREEZE:",
        "PASS"
        if overall_pass
        else "FAIL",
    )

    print(
        "================================================"
    )

    print()

    print(
        summary[
            [
                "day",
                "n_customers",
                "regularized_fraction",
                "distance_km",
                "nominal_tardiness_min",
                "max_weight_utilization",
                "max_volume_utilization",
                "solver_runtime_s",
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
