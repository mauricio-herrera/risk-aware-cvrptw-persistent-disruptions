from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import run_r3_rewardfix_val5_FROZEN_R3 as base

from revision_pipeline.config import (
    HawkesConfig,
    CouplingConfig,
    ScenarioConfig,
    ObjectiveConfig,
)

from revision_pipeline.data import load_day_data
from revision_pipeline.scenarios import generate_bank


DAYS = tuple(range(1, 10))
REPLICATES = (1, 2, 3)

MU = 0.01
BETA = 0.60
ETA = 0.35
KAPPA = 0.90

N_SEARCH = 100
N_TEST = 1000

EXPECTED_CANDIDATES = base.SEARCH_EVALUATED_CANDIDATES
EXPECTED_SEARCH_EVALS = (1 + EXPECTED_CANDIDATES) * N_SEARCH

INITIAL_ROOT = Path("R4E_CROSSDAY_INITIAL_SOLUTIONS")


def cp(routes):
    return [
        [int(x) for x in route]
        for route in routes
    ]


def seeds(day, replicate):
    """
    New seed family reserved for R4-E1.
    Same stochastic banks are shared by methods
    within a day/replicate.
    """
    offset = (
        (int(day) - 1) * 1_000_000
        +
        (int(replicate) - 1) * 100_000
    )

    return {
        "search": 143001 + offset,
        "test": 144001 + offset,
        "alns_mean": 152001 + offset,
        "alns_cvar": 153001 + offset,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        required=True,
    )

    parser.add_argument(
        "--day",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--replicate",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--out-root",
        default="R4E1_NOMINAL_CROSSDAY_OUTPUT",
    )

    args = parser.parse_args()

    day = int(args.day)
    rep = int(args.replicate)

    if day not in DAYS:
        raise ValueError("day must be 1,...,9")

    if rep not in REPLICATES:
        raise ValueError("replicate must be 1,2,3")

    seed = seeds(day, rep)

    out = (
        Path(args.out_root)
        /
        f"day_{day:02d}"
        /
        f"replicate_{rep:02d}"
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    routes_dir = out / "routes"

    routes_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    d = load_day_data(
        args.data_root,
        day,
    )

    initial_file = (
        INITIAL_ROOT
        /
        f"day_{day:02d}"
        /
        "OR-Tools.json"
    )

    if not initial_file.exists():
        raise FileNotFoundError(
            initial_file
        )

    initial = cp(
        json.loads(
            initial_file.read_text()
        )
    )

    if not base.feasible(
        initial,
        d,
        base.K,
        base.CAPACITY_SLACK,
    ):
        raise RuntimeError(
            "Frozen initial route infeasible."
        )

    horizon = float(
        d.orders.lat_min.max()
        +
        60.0
    )

    hawkes = HawkesConfig(
        mu=MU,
        beta=BETA,
        eta=ETA,
        horizon_min=horizon,
    )

    scenario_cfg = ScenarioConfig(
        method="pert",
        pert_lambda=4.0,
    )

    coupling = CouplingConfig(
        kappa=KAPPA,
    )

    search_bank = generate_bank(
        d,
        hawkes,
        scenario_cfg,
        N_SEARCH,
        seed["search"],
    )

    test_bank = generate_bank(
        d,
        hawkes,
        scenario_cfg,
        N_TEST,
        seed["test"],
    )

    print("=" * 72)
    print("R4-E1 NOMINAL CROSS-DAY BENCHMARK")
    print(f"DAY {day} — REPLICATE {rep}")
    print("=" * 72)

    print("customers       :", d.n_nodes - 1)
    print("horizon         :", f"{horizon:.6f}")
    print("search seed     :", seed["search"])
    print("test seed       :", seed["test"])
    print("ALNS-Mean seed  :", seed["alns_mean"])
    print("ALNS-CVaR seed  :", seed["alns_cvar"])
    print("expected budget :", EXPECTED_SEARCH_EVALS)

    methods = {
        "OR-Tools": cp(initial)
    }

    search_info = {}

    # ========================================================
    # ALNS-MEAN
    # ========================================================

    print()
    print("Running ALNS-Mean...")

    obj_mean = ObjectiveConfig(
        risk_mode="mean",
        alpha=base.ALPHA,
    )

    t0 = time.perf_counter()

    mean_result = base.run_alns_stochastic(
        d,
        initial,
        search_bank,
        coupling,
        obj_mean,
        seed["alns_mean"],
    )

    mean_wall = time.perf_counter() - t0

    methods["ALNS-Mean"] = cp(
        mean_result["routes"]
    )

    search_info["ALNS-Mean"] = mean_result

    # ========================================================
    # ALNS-CVAR
    # ========================================================

    print("Running ALNS-CVaR...")

    obj_cvar = ObjectiveConfig(
        risk_mode="cvar",
        alpha=base.ALPHA,
    )

    t0 = time.perf_counter()

    cvar_result = base.run_alns_stochastic(
        d,
        initial,
        search_bank,
        coupling,
        obj_cvar,
        seed["alns_cvar"],
    )

    cvar_wall = time.perf_counter() - t0

    methods["ALNS-CVaR"] = cp(
        cvar_result["routes"]
    )

    search_info["ALNS-CVaR"] = cvar_result

    # ========================================================
    # SEARCH BUDGET GATE
    # ========================================================

    for method in (
        "ALNS-Mean",
        "ALNS-CVaR",
    ):

        z = search_info[method]

        evals = int(
            z["scenario_evals"]
        )

        candidates = int(
            z["evaluated_candidates"]
        )

        if (
            evals != EXPECTED_SEARCH_EVALS
            or
            candidates != EXPECTED_CANDIDATES
        ):
            raise RuntimeError(
                f"Budget failure {method}: "
                f"evals={evals}, "
                f"candidates={candidates}"
            )

    print("Search-budget gate: PASS")

    # ========================================================
    # COMMON INDEPENDENT TEST
    # ========================================================

    rows = []
    scenario_cols = {
        "scenario_id":
            np.arange(
                N_TEST,
                dtype=int,
            )
    }

    for method, routes in methods.items():

        if not base.feasible(
            routes,
            d,
            base.K,
            base.CAPACITY_SLACK,
        ):
            raise RuntimeError(
                f"Infeasible final route: {method}"
            )

        det = base.deterministic_stats(
            routes,
            d,
            base.K,
            base.CAPACITY_SLACK,
        )

        risk = base.risk_eval(
            routes,
            d,
            test_bank,
            coupling,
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
            alg_seed = 0
            evals = 0
            candidates = 0
            decisions = 0
            nulls = 0
            runtime = 0.0
            wall = 0.0

        else:
            z = search_info[method]

            alg_seed = (
                seed["alns_mean"]
                if method == "ALNS-Mean"
                else seed["alns_cvar"]
            )

            evals = int(
                z["scenario_evals"]
            )

            candidates = int(
                z["evaluated_candidates"]
            )

            decisions = int(
                z["operator_decisions"]
            )

            nulls = int(
                z["null_proposals"]
            )

            runtime = float(
                z["runtime_s"]
            )

            wall = (
                mean_wall
                if method == "ALNS-Mean"
                else cvar_wall
            )

        rows.append({
            "day": day,
            "replicate": rep,
            "method": method,

            "n_customers":
                int(d.n_nodes - 1),

            "horizon_min":
                horizon,

            "seed_search":
                seed["search"],

            "seed_test":
                seed["test"],

            "seed_algorithm":
                alg_seed,

            "hawkes_mu":
                MU,

            "hawkes_beta":
                BETA,

            "hawkes_eta":
                ETA,

            "kappa":
                KAPPA,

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
                float(
                    1.0
                    +
                    KAPPA
                    *
                    risk[
                        "omi_exposure_mean"
                    ]
                ),

            "J_mean_test":
                float(J_mean),

            "J_cvar_test":
                float(J_cvar),

            "search_scenario_evals":
                evals,

            "search_evaluated_candidates":
                candidates,

            "search_operator_decisions":
                decisions,

            "search_null_proposals":
                nulls,

            "search_runtime_s":
                runtime,

            "external_wall_s":
                float(wall),
        })

        scenario_cols[method] = (
            risk[
                "per_scenario_tardiness"
            ].copy()
        )

        base.save_routes(
            routes_dir
            /
            f"{method}.json",
            routes,
        )

    summary = pd.DataFrame(
        rows
    )

    summary.to_csv(
        out / "summary.csv",
        index=False,
    )

    pd.DataFrame(
        scenario_cols
    ).to_csv(
        out
        /
        "per_scenario_tardiness.csv",
        index=False,
    )

    x = summary.set_index(
        "method"
    )

    contrasts = {
        "day":
            day,

        "replicate":
            rep,

        "Jcvar_gain_mean_minus_cvar":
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

        "tail_gain_mean_minus_cvar":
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

        "Jmean_gain_OR_minus_ALNSMean":
            float(
                x.loc[
                    "OR-Tools",
                    "J_mean_test",
                ]
                -
                x.loc[
                    "ALNS-Mean",
                    "J_mean_test",
                ]
            ),

        "Jcvar_gain_OR_minus_ALNSCVAR":
            float(
                x.loc[
                    "OR-Tools",
                    "J_cvar_test",
                ]
                -
                x.loc[
                    "ALNS-CVaR",
                    "J_cvar_test",
                ]
            ),
    }

    pd.DataFrame(
        [contrasts]
    ).to_csv(
        out / "contrasts.csv",
        index=False,
    )

    report = {
        "stage":
            "R4-E1 nominal cross-day benchmark",

        "day":
            day,

        "replicate":
            rep,

        "seeds":
            seed,

        "n_search":
            N_SEARCH,

        "n_test":
            N_TEST,

        "expected_candidates":
            EXPECTED_CANDIDATES,

        "expected_search_scenario_evals":
            EXPECTED_SEARCH_EVALS,

        "overall_pass":
            True,
    }

    (
        out / "report.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
        )
    )

    print()
    print(
        summary[
            [
                "method",
                "distance_km",
                "tard_mean",
                "tard_cvar95",
                "on_time_mean",
                "J_mean_test",
                "J_cvar_test",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print(
        "J_CVaR gain Mean-CVaR:",
        f"{contrasts['Jcvar_gain_mean_minus_cvar']:+.6f}"
    )

    print(
        "Tail gain Mean-CVaR  :",
        f"{contrasts['tail_gain_mean_minus_cvar']:+.6f}"
    )

    print()
    print("=" * 72)
    print(
        f"R4-E1 DAY {day} REP {rep}: PASS"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
