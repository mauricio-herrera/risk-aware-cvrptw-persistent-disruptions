from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import run_r3_rewardfix_val5_FROZEN_R3 as base

from revision_pipeline.config import (
    CouplingConfig,
    ScenarioConfig,
    ObjectiveConfig,
)

from revision_pipeline.data import load_day_data
from revision_pipeline.scenarios import generate_bank

from r4_matched_memory_FROZEN_R4A import (
    event_config,
    impact_config,
    evaluate_matched,
)


# ============================================================
# R4-C MEAN-IMPACT-MATCHED ROUTING SMOKE
# ============================================================

DAY = 1

ETAS = (
    0.00,
    0.35,
    0.70,
)

N_SEARCH = 100
N_TEST = 1000

SEED_SEARCH = 43001
SEED_TEST = 44001

SEED_ALNS_MEAN = 52001
SEED_ALNS_CVAR = 53001

EXPECTED_SEARCH_EVALS = (
    1 + base.SEARCH_EVALUATED_CANDIDATES
) * N_SEARCH

KAPPA_MAP_FILE = (
    Path("R4C_MEAN_IMPACT_CALIBRATION_OUTPUT")
    /
    "R4C_KAPPA_MAP.json"
)


def cp(routes):
    return [
        list(map(int, r))
        for r in routes
    ]


def eta_tag(eta):
    return (
        f"{eta:.2f}"
        .replace(".", "p")
    )


def load_kappa_map():

    if not KAPPA_MAP_FILE.exists():
        raise FileNotFoundError(
            KAPPA_MAP_FILE
        )

    raw = json.loads(
        KAPPA_MAP_FILE.read_text()
    )

    return {
        float(k):
            float(v)
        for k, v in raw.items()
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        required=True,
    )

    parser.add_argument(
        "--out",
        default="R4C_ROUTING_SMOKE_OUTPUT",
    )

    args = parser.parse_args()

    out = Path(args.out)

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    d = load_day_data(
        args.data_root,
        DAY,
    )

    horizon = float(
        d.orders.lat_min.max()
        +
        60.0
    )

    scenario_cfg = ScenarioConfig(
        method="pert",
        pert_lambda=4.0,
    )

    impact = impact_config(
        horizon
    )

    kappa_map = load_kappa_map()

    for eta in ETAS:

        if eta not in kappa_map:
            raise RuntimeError(
                f"Missing kappa for eta={eta}"
            )

    # Exact nominal preservation.
    if kappa_map[0.35] != 0.90:
        raise RuntimeError(
            "Nominal eta=.35 must preserve "
            "kappa=0.90 exactly."
        )

    # No clipping anywhere because OMI < 1.
    for eta in ETAS:

        if (
            1.0
            +
            kappa_map[eta]
            >
            3.0
        ):
            raise RuntimeError(
                f"Potential upper clipping "
                f"at eta={eta}"
            )

    # --------------------------------------------------------
    # Frozen V5 initial route
    # --------------------------------------------------------

    initial_file = (
        Path("R2A_V5_OUTPUT")
        /
        "routes"
        /
        "OR-Tools.json"
    )

    if not initial_file.exists():
        raise FileNotFoundError(
            initial_file
        )

    initial = json.loads(
        initial_file.read_text()
    )

    if not base.feasible(
        initial,
        d,
        base.K,
        base.CAPACITY_SLACK,
    ):
        raise RuntimeError(
            "Frozen OR-Tools route "
            "is infeasible."
        )

    print(
        "=============================================="
    )
    print(
        "R4-C MEAN-IMPACT-MATCHED ROUTING SMOKE"
    )
    print(
        "=============================================="
    )

    print(
        f"Day                  : {DAY}"
    )

    print(
        f"Horizon              : {horizon:.6f}"
    )

    print(
        f"Search scenarios     : {N_SEARCH}"
    )

    print(
        f"Test scenarios       : {N_TEST}"
    )

    print(
        f"Search budget        : "
        f"{EXPECTED_SEARCH_EVALS}"
    )

    print()

    for eta in ETAS:

        print(
            f"eta={eta:.2f} "
            f"kappa={kappa_map[eta]:.12f} "
            f"max_multiplier_bound="
            f"{1.0+kappa_map[eta]:.6f}"
        )

    all_rows = []
    per_scenario = {}
    routes_by_eta = {}

    original_risk_eval = (
        base.risk_eval
    )

    try:

        for eta in ETAS:

            print()
            print(
                "----------------------------------------------"
            )
            print(
                f"ETA = {eta:.2f}"
            )
            print(
                "----------------------------------------------"
            )

            event_hawkes = event_config(
                eta,
                horizon,
            )

            kappa = float(
                kappa_map[eta]
            )

            coupling = CouplingConfig(
                kappa=kappa,
            )

            print(
                f"event mu={event_hawkes.mu:.12f}, "
                f"beta={event_hawkes.beta:.3f}, "
                f"eta={event_hawkes.eta:.2f}"
            )

            print(
                f"coupling kappa={kappa:.12f}"
            )

            search_bank = generate_bank(
                d,
                event_hawkes,
                scenario_cfg,
                N_SEARCH,
                SEED_SEARCH,
            )

            test_bank = generate_bank(
                d,
                event_hawkes,
                scenario_cfg,
                N_TEST,
                SEED_TEST,
            )

            # ------------------------------------------------
            # Replace only stochastic risk evaluator.
            # ALNS engine, neighborhood, SA dynamics,
            # q distribution, seeds, initial route and
            # candidate budget remain frozen.
            # ------------------------------------------------

            def matched_risk_eval(
                routes,
                d_arg,
                bank_arg,
                coupling_arg,
            ):
                return evaluate_matched(
                    routes,
                    d_arg,
                    bank_arg,
                    coupling_arg,
                    impact,
                    base.ALPHA,
                )

            base.risk_eval = (
                matched_risk_eval
            )

            methods = {
                "OR-Tools":
                    cp(initial),
            }

            search_info = {}

            # =================================================
            # ALNS Mean
            # =================================================

            print(
                "Running ALNS-Mean..."
            )

            obj_mean = ObjectiveConfig(
                risk_mode="mean",
                alpha=base.ALPHA,
            )

            t0 = time.perf_counter()

            mean_result = (
                base.run_alns_stochastic(
                    d,
                    initial,
                    search_bank,
                    coupling,
                    obj_mean,
                    SEED_ALNS_MEAN,
                )
            )

            mean_wall = (
                time.perf_counter()
                -
                t0
            )

            methods[
                "ALNS-Mean"
            ] = cp(
                mean_result["routes"]
            )

            search_info[
                "ALNS-Mean"
            ] = mean_result

            # =================================================
            # ALNS CVaR
            # =================================================

            print(
                "Running ALNS-CVaR..."
            )

            obj_cvar = ObjectiveConfig(
                risk_mode="cvar",
                alpha=base.ALPHA,
            )

            t0 = time.perf_counter()

            cvar_result = (
                base.run_alns_stochastic(
                    d,
                    initial,
                    search_bank,
                    coupling,
                    obj_cvar,
                    SEED_ALNS_CVAR,
                )
            )

            cvar_wall = (
                time.perf_counter()
                -
                t0
            )

            methods[
                "ALNS-CVaR"
            ] = cp(
                cvar_result["routes"]
            )

            search_info[
                "ALNS-CVaR"
            ] = cvar_result

            # =================================================
            # Search-budget gate
            # =================================================

            for method in (
                "ALNS-Mean",
                "ALNS-CVaR",
            ):

                z = search_info[
                    method
                ]

                evals = int(
                    z["scenario_evals"]
                )

                candidates = int(
                    z[
                        "evaluated_candidates"
                    ]
                )

                ok = (
                    evals
                    ==
                    EXPECTED_SEARCH_EVALS
                    and
                    candidates
                    ==
                    base.SEARCH_EVALUATED_CANDIDATES
                )

                if not ok:

                    raise RuntimeError(
                        f"{method} budget failure "
                        f"eta={eta}: "
                        f"evals={evals}, "
                        f"candidates={candidates}"
                    )

            print(
                "Search-budget gate: PASS"
            )

            # =================================================
            # Independent common test
            # =================================================

            print(
                "Evaluating common test bank..."
            )

            eta_routes = {}

            for method, routes in methods.items():

                det = (
                    base.deterministic_stats(
                        routes,
                        d,
                        base.K,
                        base.CAPACITY_SLACK,
                    )
                )

                risk = evaluate_matched(
                    routes,
                    d,
                    test_bank,
                    coupling,
                    impact,
                    base.ALPHA,
                )

                J_mean = base.score(
                    det,
                    risk,
                    ObjectiveConfig(
                        risk_mode="mean",
                        alpha=base.ALPHA,
                    ),
                )

                J_cvar = base.score(
                    det,
                    risk,
                    ObjectiveConfig(
                        risk_mode="cvar",
                        alpha=base.ALPHA,
                    ),
                )

                sampled_multiplier_mean = (
                    1.0
                    +
                    kappa
                    *
                    float(
                        risk[
                            "omi_exposure_mean"
                        ]
                    )
                )

                sampled_multiplier_maxmean = (
                    1.0
                    +
                    kappa
                    *
                    float(
                        risk[
                            "omi_exposure_max"
                        ]
                    )
                )

                if method == "OR-Tools":

                    search_evals = 0
                    candidates = 0
                    decisions = 0
                    nulls = 0
                    runtime = 0.0

                else:

                    z = search_info[
                        method
                    ]

                    search_evals = int(
                        z["scenario_evals"]
                    )

                    candidates = int(
                        z[
                            "evaluated_candidates"
                        ]
                    )

                    decisions = int(
                        z[
                            "operator_decisions"
                        ]
                    )

                    nulls = int(
                        z[
                            "null_proposals"
                        ]
                    )

                    runtime = float(
                        z["runtime_s"]
                    )

                all_rows.append({
                    "eta":
                        eta,

                    "method":
                        method,

                    "event_mu":
                        event_hawkes.mu,

                    "event_beta":
                        event_hawkes.beta,

                    "event_eta":
                        event_hawkes.eta,

                    "kappa":
                        kappa,

                    "distance_km":
                        float(
                            det["distance_km"]
                        ),

                    "nominal_tardiness_min":
                        float(
                            det[
                                "nominal_tardiness_min"
                            ]
                        ),

                    "tard_mean":
                        float(
                            risk["tard_mean"]
                        ),

                    "tard_std":
                        float(
                            risk["tard_std"]
                        ),

                    "tard_var95":
                        float(
                            risk["tard_var"]
                        ),

                    "tard_cvar95":
                        float(
                            risk["tard_cvar"]
                        ),

                    "on_time_mean":
                        float(
                            risk["on_time_mean"]
                        ),

                    "max_tard_mean":
                        float(
                            risk["max_tard_mean"]
                        ),

                    "omi_exposure_mean":
                        float(
                            risk[
                                "omi_exposure_mean"
                            ]
                        ),

                    "omi_exposure_max":
                        float(
                            risk[
                                "omi_exposure_max"
                            ]
                        ),

                    "route_sampled_multiplier_mean":
                        sampled_multiplier_mean,

                    "route_sampled_multiplier_maxmean":
                        sampled_multiplier_maxmean,

                    "J_mean_test":
                        float(J_mean),

                    "J_cvar_test":
                        float(J_cvar),

                    "search_scenario_evals":
                        search_evals,

                    "search_evaluated_candidates":
                        candidates,

                    "search_operator_decisions":
                        decisions,

                    "search_null_proposals":
                        nulls,

                    "search_runtime_s":
                        runtime,

                    "external_wall_s":
                        (
                            mean_wall
                            if method
                            ==
                            "ALNS-Mean"
                            else
                            cvar_wall
                            if method
                            ==
                            "ALNS-CVaR"
                            else
                            0.0
                        ),
                })

                per_scenario[
                    (
                        eta,
                        method,
                    )
                ] = risk[
                    "per_scenario_tardiness"
                ].copy()

                eta_routes[
                    method
                ] = cp(routes)

            routes_by_eta[
                eta
            ] = eta_routes

            eta_dir = (
                out
                /
                f"eta_{eta_tag(eta)}"
            )

            eta_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            for method, routes in (
                eta_routes.items()
            ):

                base.save_routes(
                    eta_dir
                    /
                    f"{method}.json",
                    routes,
                )

        # =====================================================
        # Save outputs
        # =====================================================

        summary = pd.DataFrame(
            all_rows
        )

        summary.to_csv(
            out
            /
            "R4C_ROUTING_SUMMARY.csv",
            index=False,
        )

        paired = pd.DataFrame({
            "scenario_id":
                np.arange(
                    N_TEST,
                    dtype=int,
                )
        })

        for eta in ETAS:

            for method in (
                "OR-Tools",
                "ALNS-Mean",
                "ALNS-CVaR",
            ):

                paired[
                    f"eta_{eta_tag(eta)}"
                    f"__{method}"
                ] = per_scenario[
                    (
                        eta,
                        method,
                    )
                ]

        paired.to_csv(
            out
            /
            "R4C_PER_SCENARIO_TARDINESS.csv",
            index=False,
        )

        # =====================================================
        # G4 — exact nominal eta=.35 regression to R3
        # =====================================================

        print()
        print(
            "[G4] ETA=.35 NOMINAL ROUTING REGRESSION"
        )

        r3_root = (
            Path(
                "R3_REWARDFIX_VAL5_OUTPUT"
            )
            /
            "replicate_01"
        )

        r3_summary_file = (
            r3_root
            /
            "summary.csv"
        )

        if not r3_summary_file.exists():
            raise FileNotFoundError(
                r3_summary_file
            )

        r3 = (
            pd.read_csv(
                r3_summary_file
            )
            .set_index("method")
        )

        current = (
            summary[
                np.isclose(
                    summary["eta"],
                    0.35,
                    atol=1e-15,
                    rtol=0.0,
                )
            ]
            .set_index("method")
        )

        scientific_cols = (
            "distance_km",
            "nominal_tardiness_min",
            "tard_mean",
            "tard_std",
            "tard_var95",
            "tard_cvar95",
            "on_time_mean",
            "max_tard_mean",
            "omi_exposure_mean",
            "omi_exposure_max",
            "J_mean_test",
            "J_cvar_test",
            "search_scenario_evals",
            "search_evaluated_candidates",
            "search_operator_decisions",
            "search_null_proposals",
        )

        failures = []

        for method in (
            "OR-Tools",
            "ALNS-Mean",
            "ALNS-CVaR",
        ):

            print()
            print(method)

            for col in scientific_cols:

                old = float(
                    r3.loc[
                        method,
                        col,
                    ]
                )

                new = float(
                    current.loc[
                        method,
                        col,
                    ]
                )

                delta = (
                    new - old
                )

                ok = np.isclose(
                    old,
                    new,
                    atol=1e-12,
                    rtol=0.0,
                )

                print(
                    f"  {col:31s} "
                    f"{'PASS' if ok else 'FAIL'} "
                    f"delta={delta:+.3e}"
                )

                if not ok:

                    failures.append(
                        [
                            method,
                            col,
                            old,
                            new,
                        ]
                    )

            r3_route = json.loads(
                (
                    r3_root
                    /
                    "routes"
                    /
                    f"{method}.json"
                ).read_text()
            )

            route_ok = (
                r3_route
                ==
                routes_by_eta[
                    0.35
                ][method]
            )

            print(
                "  route                           "
                +
                (
                    "PASS"
                    if route_ok
                    else "FAIL"
                )
            )

            if not route_ok:

                failures.append(
                    [
                        method,
                        "route",
                        "R3",
                        "R4C",
                    ]
                )

        g4 = (
            len(failures)
            ==
            0
        )

        print()
        print(
            "G4 ETA=.35 REGRESSION:",
            "PASS" if g4 else "FAIL",
        )

        # =====================================================
        # Compact scientific table
        # =====================================================

        print()
        print(
            "=============================================="
        )
        print(
            "R4-C ROUTING RESULTS"
        )
        print(
            "=============================================="
        )

        display_cols = [
            "eta",
            "method",
            "kappa",
            "distance_km",
            "tard_mean",
            "tard_cvar95",
            "on_time_mean",
            "omi_exposure_mean",
            "route_sampled_multiplier_mean",
            "J_mean_test",
            "J_cvar_test",
            "search_scenario_evals",
        ]

        print(
            summary[
                display_cols
            ]
            .sort_values(
                [
                    "eta",
                    "method",
                ]
            )
            .to_string(
                index=False
            )
        )

        # =====================================================
        # Diagnostic CVaR value table
        # =====================================================

        value_rows = []

        for eta in ETAS:

            x = (
                summary[
                    np.isclose(
                        summary["eta"],
                        eta,
                        atol=1e-15,
                        rtol=0.0,
                    )
                ]
                .set_index("method")
            )

            value_rows.append({
                "eta":
                    eta,

                "tail_cvar_gain":
                    float(
                        x.loc[
                            "ALNS-Mean",
                            "tard_cvar95",
                        ]
                        -
                        x.loc[
                            "ALNS-CVaR",
                            "tard_cvar95",
                        ]
                    ),

                "aligned_Jcvar_gain":
                    float(
                        x.loc[
                            "ALNS-Mean",
                            "J_cvar_test",
                        ]
                        -
                        x.loc[
                            "ALNS-CVaR",
                            "J_cvar_test",
                        ]
                    ),

                "mean_objective_tradeoff":
                    float(
                        x.loc[
                            "ALNS-CVaR",
                            "J_mean_test",
                        ]
                        -
                        x.loc[
                            "ALNS-Mean",
                            "J_mean_test",
                        ]
                    ),
            })

        value_df = pd.DataFrame(
            value_rows
        )

        value_df.to_csv(
            out
            /
            "R4C_CVAR_VALUE_DIAGNOSTIC.csv",
            index=False,
        )

        print()
        print(
            "CVaR VALUE DIAGNOSTIC"
        )

        print(
            value_df.to_string(
                index=False
            )
        )

        report = {
            "stage":
                (
                    "R4-C mean-impact-matched "
                    "persistence routing smoke"
                ),

            "day":
                DAY,

            "etas":
                list(ETAS),

            "kappa_map": {
                f"{eta:.2f}":
                    kappa_map[eta]
                for eta in ETAS
            },

            "n_search":
                N_SEARCH,

            "n_test":
                N_TEST,

            "search_seed":
                SEED_SEARCH,

            "test_seed":
                SEED_TEST,

            "expected_search_scenario_evals":
                EXPECTED_SEARCH_EVALS,

            "nominal_eta035_regression_pass":
                g4,

            "nominal_eta035_failures":
                failures,

            "overall_pass":
                g4,
        }

        (
            out
            /
            "R4C_ROUTING_SMOKE_REPORT.json"
        ).write_text(
            json.dumps(
                report,
                indent=2,
            )
        )

        print()
        print(
            "=============================================="
        )

        print(
            "R4-C ROUTING SMOKE:",
            "PASS" if g4 else "FAIL",
        )

        print(
            "=============================================="
        )

        if not g4:
            raise SystemExit(1)

    finally:

        base.risk_eval = (
            original_risk_eval
        )


if __name__ == "__main__":
    main()
