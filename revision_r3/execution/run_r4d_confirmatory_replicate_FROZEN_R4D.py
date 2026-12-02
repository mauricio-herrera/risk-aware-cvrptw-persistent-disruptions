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
# R4-D CONFIRMATORY MULTISEED
# One replicate
# ============================================================

DAY = 1

ETAS = (
    0.00,
    0.35,
    0.70,
)

N_SEARCH = 100
N_TEST = 1000

BASE_SEED_SEARCH = 43001
BASE_SEED_TEST = 44001

BASE_SEED_ALNS_MEAN = 52001
BASE_SEED_ALNS_CVAR = 53001

REPLICATE_SEED_OFFSET = 100_000

EXPECTED_SEARCH_EVALS = (
    1
    +
    base.SEARCH_EVALUATED_CANDIDATES
) * N_SEARCH

KAPPA_MAP_FILE = (
    Path(
        "R4C_MEAN_IMPACT_CALIBRATION_OUTPUT"
    )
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


def replicate_seeds(rep):

    offset = (
        int(rep) - 1
    ) * REPLICATE_SEED_OFFSET

    return {
        "search":
            BASE_SEED_SEARCH
            +
            offset,

        "test":
            BASE_SEED_TEST
            +
            offset,

        "alns_mean":
            BASE_SEED_ALNS_MEAN
            +
            offset,

        "alns_cvar":
            BASE_SEED_ALNS_CVAR
            +
            offset,
    }


def load_kappa_map():

    if not KAPPA_MAP_FILE.exists():
        raise FileNotFoundError(
            KAPPA_MAP_FILE
        )

    raw = json.loads(
        KAPPA_MAP_FILE.read_text()
    )

    result = {
        float(k):
            float(v)
        for k, v in raw.items()
    }

    for eta in ETAS:

        if eta not in result:
            raise RuntimeError(
                f"Missing frozen kappa for eta={eta}"
            )

    if result[0.35] != 0.90:
        raise RuntimeError(
            "Frozen nominal kappa is not exactly 0.90."
        )

    return result


def exact_base_bank_equal(
    bank_a,
    bank_b,
):

    if len(bank_a.scenarios) != len(
        bank_b.scenarios
    ):
        return False

    for a, b in zip(
        bank_a.scenarios,
        bank_b.scenarios,
    ):

        if not np.array_equal(
            a.base_tt_min,
            b.base_tt_min,
        ):
            return False

    return True


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        required=True,
    )

    parser.add_argument(
        "--replicate",
        required=True,
        type=int,
    )

    parser.add_argument(
        "--out-root",
        default=(
            "R4D_CONFIRMATORY_MULTISEED_OUTPUT"
        ),
    )

    args = parser.parse_args()

    rep = int(
        args.replicate
    )

    if not (1 <= rep <= 10):
        raise ValueError(
            "replicate must be 1,...,10"
        )

    seeds = replicate_seeds(
        rep
    )

    out = (
        Path(args.out_root)
        /
        f"replicate_{rep:02d}"
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    routes_dir = (
        out
        /
        "routes"
    )

    routes_dir.mkdir(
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

        if (
            1.0
            +
            kappa_map[eta]
            >
            3.0
        ):
            raise RuntimeError(
                f"Potential multiplier clipping "
                f"at eta={eta}"
            )

    # --------------------------------------------------------
    # Frozen deterministic initial solution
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
            "Frozen OR-Tools route infeasible."
        )

    print(
        "================================================"
    )
    print(
        "R4-D CONFIRMATORY MULTISEED"
    )
    print(
        f"REPLICATE {rep:02d}"
    )
    print(
        "================================================"
    )

    print(
        f"search seed      : {seeds['search']}"
    )

    print(
        f"test seed        : {seeds['test']}"
    )

    print(
        f"ALNS-Mean seed   : {seeds['alns_mean']}"
    )

    print(
        f"ALNS-CVaR seed   : {seeds['alns_cvar']}"
    )

    print(
        f"search budget    : {EXPECTED_SEARCH_EVALS}"
    )

    rows = []
    per_scenario = {}
    routes_by_eta = {}

    reference_search_bank = None
    reference_test_bank = None

    crn_search_pass = True
    crn_test_pass = True

    original_risk_eval = (
        base.risk_eval
    )

    try:

        for eta in ETAS:

            print()
            print(
                "------------------------------------------------"
            )
            print(
                f"ETA = {eta:.2f}"
            )
            print(
                "------------------------------------------------"
            )

            hawkes = event_config(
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
                f"mu={hawkes.mu:.12f} "
                f"beta={hawkes.beta:.3f} "
                f"eta={hawkes.eta:.2f} "
                f"kappa={kappa:.12f}"
            )

            search_bank = generate_bank(
                d,
                hawkes,
                scenario_cfg,
                N_SEARCH,
                seeds["search"],
            )

            test_bank = generate_bank(
                d,
                hawkes,
                scenario_cfg,
                N_TEST,
                seeds["test"],
            )

            # =================================================
            # CRN gate for PERT draws
            # =================================================

            if reference_search_bank is None:

                reference_search_bank = (
                    search_bank
                )

                reference_test_bank = (
                    test_bank
                )

            else:

                crn_search_pass &= (
                    exact_base_bank_equal(
                        reference_search_bank,
                        search_bank,
                    )
                )

                crn_test_pass &= (
                    exact_base_bank_equal(
                        reference_test_bank,
                        test_bank,
                    )
                )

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

            wall0 = time.perf_counter()

            mean_result = (
                base.run_alns_stochastic(
                    d,
                    initial,
                    search_bank,
                    coupling,
                    obj_mean,
                    seeds[
                        "alns_mean"
                    ],
                )
            )

            mean_wall = (
                time.perf_counter()
                -
                wall0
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

            wall0 = time.perf_counter()

            cvar_result = (
                base.run_alns_stochastic(
                    d,
                    initial,
                    search_bank,
                    coupling,
                    obj_cvar,
                    seeds[
                        "alns_cvar"
                    ],
                )
            )

            cvar_wall = (
                time.perf_counter()
                -
                wall0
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
            # Search budget gate
            # =================================================

            for method in (
                "ALNS-Mean",
                "ALNS-CVaR",
            ):

                z = search_info[
                    method
                ]

                n_eval = int(
                    z["scenario_evals"]
                )

                n_candidates = int(
                    z[
                        "evaluated_candidates"
                    ]
                )

                if (
                    n_eval
                    !=
                    EXPECTED_SEARCH_EVALS
                    or
                    n_candidates
                    !=
                    base.SEARCH_EVALUATED_CANDIDATES
                ):
                    raise RuntimeError(
                        f"{method} budget failure "
                        f"at eta={eta}: "
                        f"evals={n_eval}, "
                        f"candidates={n_candidates}"
                    )

            print(
                "Search-budget gate: PASS"
            )

            # =================================================
            # Common independent test
            # =================================================

            eta_routes = {}

            for method, routes in (
                methods.items()
            ):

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

                if method == "OR-Tools":

                    search_evals = 0
                    candidates = 0
                    decisions = 0
                    nulls = 0
                    runtime = 0.0
                    external_wall = 0.0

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

                    external_wall = (
                        mean_wall
                        if method
                        ==
                        "ALNS-Mean"
                        else
                        cvar_wall
                    )

                rows.append({
                    "replicate":
                        rep,

                    "eta":
                        eta,

                    "method":
                        method,

                    "seed_search":
                        seeds["search"],

                    "seed_test":
                        seeds["test"],

                    "seed_algorithm":
                        (
                            0
                            if method
                            ==
                            "OR-Tools"
                            else
                            seeds[
                                "alns_mean"
                            ]
                            if method
                            ==
                            "ALNS-Mean"
                            else
                            seeds[
                                "alns_cvar"
                            ]
                        ),

                    "event_mu":
                        hawkes.mu,

                    "event_beta":
                        hawkes.beta,

                    "event_eta":
                        hawkes.eta,

                    "kappa":
                        kappa,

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

                    "tard_mean":
                        float(
                            risk[
                                "tard_mean"
                            ]
                        ),

                    "tard_std":
                        float(
                            risk[
                                "tard_std"
                            ]
                        ),

                    "tard_var95":
                        float(
                            risk[
                                "tard_var"
                            ]
                        ),

                    "tard_cvar95":
                        float(
                            risk[
                                "tard_cvar"
                            ]
                        ),

                    "on_time_mean":
                        float(
                            risk[
                                "on_time_mean"
                            ]
                        ),

                    "max_tard_mean":
                        float(
                            risk[
                                "max_tard_mean"
                            ]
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
                        float(
                            1.0
                            +
                            kappa
                            *
                            risk[
                                "omi_exposure_mean"
                            ]
                        ),

                    "J_mean_test":
                        float(
                            J_mean
                        ),

                    "J_cvar_test":
                        float(
                            J_cvar
                        ),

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
                        external_wall,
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
                ] = cp(
                    routes
                )

            routes_by_eta[
                eta
            ] = eta_routes

            eta_dir = (
                routes_dir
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
        # Structural CRN gate
        # =====================================================

        print()
        print(
            "[STRUCTURAL] PERT CRN"
        )

        print(
            "Search bank:",
            (
                "PASS"
                if crn_search_pass
                else "FAIL"
            ),
        )

        print(
            "Test bank  :",
            (
                "PASS"
                if crn_test_pass
                else "FAIL"
            ),
        )

        if not (
            crn_search_pass
            and
            crn_test_pass
        ):
            raise RuntimeError(
                "PERT CRN gate failed."
            )

        summary = pd.DataFrame(
            rows
        )

        summary.to_csv(
            out
            /
            "summary.csv",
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
                ] = (
                    per_scenario[
                        (
                            eta,
                            method,
                        )
                    ]
                )

        paired.to_csv(
            out
            /
            "per_scenario_tardiness.csv",
            index=False,
        )

        # =====================================================
        # Replicate 01 must reproduce R4-C smoke
        # =====================================================

        rep1_regression_pass = True
        rep1_failures = []

        if rep == 1:

            print()
            print(
                "[REGRESSION] REP01 vs R4-C SMOKE"
            )

            reference_file = (
                Path(
                    "R4C_ROUTING_SMOKE_OUTPUT"
                )
                /
                "R4C_ROUTING_SUMMARY.csv"
            )

            if not reference_file.exists():
                raise FileNotFoundError(
                    reference_file
                )

            ref = pd.read_csv(
                reference_file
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
                "route_sampled_multiplier_mean",
                "J_mean_test",
                "J_cvar_test",
                "search_scenario_evals",
                "search_evaluated_candidates",
                "search_operator_decisions",
                "search_null_proposals",
            )

            for eta in ETAS:

                for method in (
                    "OR-Tools",
                    "ALNS-Mean",
                    "ALNS-CVaR",
                ):

                    old = ref[
                        np.isclose(
                            ref["eta"],
                            eta,
                            atol=1e-15,
                            rtol=0.0,
                        )
                        &
                        (
                            ref["method"]
                            ==
                            method
                        )
                    ].iloc[0]

                    new = summary[
                        np.isclose(
                            summary["eta"],
                            eta,
                            atol=1e-15,
                            rtol=0.0,
                        )
                        &
                        (
                            summary["method"]
                            ==
                            method
                        )
                    ].iloc[0]

                    for col in (
                        scientific_cols
                    ):

                        a = float(
                            old[col]
                        )

                        b = float(
                            new[col]
                        )

                        ok = np.isclose(
                            a,
                            b,
                            atol=1e-12,
                            rtol=0.0,
                        )

                        if not ok:

                            rep1_regression_pass = (
                                False
                            )

                            rep1_failures.append(
                                [
                                    eta,
                                    method,
                                    col,
                                    a,
                                    b,
                                ]
                            )

                    old_route = json.loads(
                        (
                            Path(
                                "R4C_ROUTING_SMOKE_OUTPUT"
                            )
                            /
                            f"eta_{eta_tag(eta)}"
                            /
                            f"{method}.json"
                        ).read_text()
                    )

                    new_route = (
                        routes_by_eta[
                            eta
                        ][method]
                    )

                    if (
                        old_route
                        !=
                        new_route
                    ):

                        rep1_regression_pass = (
                            False
                        )

                        rep1_failures.append(
                            [
                                eta,
                                method,
                                "route",
                                "R4C",
                                "R4D",
                            ]
                        )

            print(
                "REP01 regression:",
                (
                    "PASS"
                    if rep1_regression_pass
                    else "FAIL"
                ),
            )

            if not rep1_regression_pass:
                raise RuntimeError(
                    "Replicate 01 failed R4-C regression."
                )

        # =====================================================
        # Compact within-replicate contrasts
        # =====================================================

        x = {}

        for eta in ETAS:

            x[eta] = (
                summary[
                    np.isclose(
                        summary["eta"],
                        eta,
                        atol=1e-15,
                        rtol=0.0,
                    )
                ]
                .set_index(
                    "method"
                )
            )

        g = {}

        tail_gain = {}

        for eta in ETAS:

            g[eta] = float(
                x[eta].loc[
                    "ALNS-Mean",
                    "J_cvar_test",
                ]
                -
                x[eta].loc[
                    "ALNS-CVaR",
                    "J_cvar_test",
                ]
            )

            tail_gain[eta] = float(
                x[eta].loc[
                    "ALNS-Mean",
                    "tard_cvar95",
                ]
                -
                x[eta].loc[
                    "ALNS-CVaR",
                    "tard_cvar95",
                ]
            )

        contrasts = {
            "replicate":
                rep,

            "C1_OR_CVaR_eta70_minus_eta0":
                float(
                    x[0.70].loc[
                        "OR-Tools",
                        "tard_cvar95",
                    ]
                    -
                    x[0.00].loc[
                        "OR-Tools",
                        "tard_cvar95",
                    ]
                ),

            "OR_mean_eta70_minus_eta0":
                float(
                    x[0.70].loc[
                        "OR-Tools",
                        "tard_mean",
                    ]
                    -
                    x[0.00].loc[
                        "OR-Tools",
                        "tard_mean",
                    ]
                ),

            "G_eta0":
                g[0.00],

            "G_eta035":
                g[0.35],

            "G_eta070":
                g[0.70],

            "C2_interaction_G70_minus_G0":
                float(
                    g[0.70]
                    -
                    g[0.00]
                ),

            "tail_gain_eta0":
                tail_gain[0.00],

            "tail_gain_eta035":
                tail_gain[0.35],

            "tail_gain_eta070":
                tail_gain[0.70],

            "tail_gain_interaction_70_minus_0":
                float(
                    tail_gain[0.70]
                    -
                    tail_gain[0.00]
                ),
        }

        pd.DataFrame(
            [contrasts]
        ).to_csv(
            out
            /
            "contrasts.csv",
            index=False,
        )

        report = {
            "stage":
                "R4-D confirmatory multiseed",

            "replicate":
                rep,

            "day":
                DAY,

            "etas":
                list(ETAS),

            "n_search":
                N_SEARCH,

            "n_test":
                N_TEST,

            "alpha":
                base.ALPHA,

            "search_evaluated_candidates":
                base.SEARCH_EVALUATED_CANDIDATES,

            "expected_search_scenario_evals":
                EXPECTED_SEARCH_EVALS,

            "seeds":
                seeds,

            "kappa_map": {
                f"{eta:.2f}":
                    kappa_map[eta]
                for eta in ETAS
            },

            "crn_search_pass":
                bool(
                    crn_search_pass
                ),

            "crn_test_pass":
                bool(
                    crn_test_pass
                ),

            "rep01_regression_pass":
                bool(
                    rep1_regression_pass
                ),

            "rep01_regression_failures":
                rep1_failures,

            "overall_pass":
                True,
        }

        (
            out
            /
            "report.json"
        ).write_text(
            json.dumps(
                report,
                indent=2,
            )
        )

        print()
        print(
            "CONTRASTS"
        )

        for k, v in (
            contrasts.items()
        ):

            if k != "replicate":
                print(
                    f"{k:38s}: "
                    f"{v:+.6f}"
                )

        print()
        print(
            "================================================"
        )

        print(
            f"R4-D REPLICATE {rep:02d}: PASS"
        )

        print(
            "================================================"
        )

    finally:

        base.risk_eval = (
            original_risk_eval
        )


if __name__ == "__main__":
    main()
