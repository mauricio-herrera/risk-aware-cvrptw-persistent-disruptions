from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


DAYS = tuple(range(1, 10))
REPLICATES = (1, 2, 3)

METHODS = (
    "OR-Tools",
    "ALNS-Mean",
    "ALNS-CVaR",
)

EXPECTED_SEARCH_EVALS = 25_100
EXPECTED_CANDIDATES = 250

BOOTSTRAP_B = 100_000
BOOTSTRAP_SEED = 20260905

INITIAL_ROOT = Path(
    "R4E_CROSSDAY_INITIAL_SOLUTIONS"
)


def bootstrap_mean_ci(x, seed):

    x = np.asarray(
        x,
        dtype=float,
    )

    rng = np.random.default_rng(
        seed
    )

    idx = rng.integers(
        0,
        len(x),
        size=(
            BOOTSTRAP_B,
            len(x),
        ),
    )

    means = x[idx].mean(
        axis=1
    )

    lo, hi = np.quantile(
        means,
        [0.025, 0.975],
    )

    return float(lo), float(hi)


def exact_signflip_p(x):

    x = np.asarray(
        x,
        dtype=float,
    )

    obs = abs(
        float(x.mean())
    )

    permuted = []

    for signs in itertools.product(
        (-1.0, 1.0),
        repeat=len(x),
    ):

        signs = np.asarray(
            signs,
            dtype=float,
        )

        permuted.append(
            abs(
                float(
                    np.mean(
                        signs * x
                    )
                )
            )
        )

    permuted = np.asarray(
        permuted,
        dtype=float,
    )

    return float(
        np.mean(
            permuted
            >=
            obs - 1e-15
        )
    )


def sign_counts(x, tol=1e-12):

    x = np.asarray(
        x,
        dtype=float,
    )

    return (
        int(np.sum(x > tol)),
        int(np.sum(np.abs(x) <= tol)),
        int(np.sum(x < -tol)),
    )


def summarize(
    name,
    x,
    seed,
    interpretation,
):

    x = np.asarray(
        x,
        dtype=float,
    )

    lo, hi = bootstrap_mean_ci(
        x,
        seed,
    )

    wins, ties, losses = sign_counts(
        x
    )

    return {
        "contrast":
            name,

        "n_days":
            len(x),

        "mean":
            float(x.mean()),

        "sd":
            float(
                x.std(ddof=1)
            ),

        "median":
            float(
                np.median(x)
            ),

        "min":
            float(x.min()),

        "max":
            float(x.max()),

        "ci95_boot_lo":
            lo,

        "ci95_boot_hi":
            hi,

        "exact_signflip_p":
            exact_signflip_p(x),

        "positive_days":
            wins,

        "ties":
            ties,

        "negative_days":
            losses,

        "interpretation":
            interpretation,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        default=(
            "R4E1_NOMINAL_CROSSDAY_OUTPUT"
        ),
    )

    args = parser.parse_args()

    root = Path(
        args.root
    )

    all_results = []
    embedded_contrasts = []

    # ========================================================
    # 1. LOAD + STRUCTURAL VALIDATION
    # ========================================================

    for day in DAYS:

        frozen_initial_file = (
            INITIAL_ROOT
            /
            f"day_{day:02d}"
            /
            "OR-Tools.json"
        )

        if not frozen_initial_file.exists():
            raise FileNotFoundError(
                frozen_initial_file
            )

        frozen_initial = json.loads(
            frozen_initial_file.read_text()
        )

        for rep in REPLICATES:

            rep_dir = (
                root
                /
                f"day_{day:02d}"
                /
                f"replicate_{rep:02d}"
            )

            summary_file = (
                rep_dir
                /
                "summary.csv"
            )

            contrast_file = (
                rep_dir
                /
                "contrasts.csv"
            )

            report_file = (
                rep_dir
                /
                "report.json"
            )

            ort_route_file = (
                rep_dir
                /
                "routes"
                /
                "OR-Tools.json"
            )

            for path in (
                summary_file,
                contrast_file,
                report_file,
                ort_route_file,
            ):

                if not path.exists():
                    raise FileNotFoundError(
                        path
                    )

            report = json.loads(
                report_file.read_text()
            )

            if not report.get(
                "overall_pass",
                False,
            ):
                raise RuntimeError(
                    f"Report not PASS: "
                    f"day={day}, rep={rep}"
                )

            df = pd.read_csv(
                summary_file
            )

            if len(df) != 3:

                raise RuntimeError(
                    f"Expected 3 methods: "
                    f"day={day}, rep={rep}"
                )

            if set(df["method"]) != set(
                METHODS
            ):

                raise RuntimeError(
                    f"Method set mismatch: "
                    f"day={day}, rep={rep}"
                )

            # -----------------------------------------------
            # Frozen OR route gate
            # -----------------------------------------------

            observed_initial = json.loads(
                ort_route_file.read_text()
            )

            if (
                observed_initial
                !=
                frozen_initial
            ):

                raise RuntimeError(
                    f"Frozen OR route mismatch: "
                    f"day={day}, rep={rep}"
                )

            # -----------------------------------------------
            # Search-budget gate
            # -----------------------------------------------

            for method in (
                "ALNS-Mean",
                "ALNS-CVaR",
            ):

                z = df[
                    df["method"]
                    ==
                    method
                ].iloc[0]

                if int(
                    z[
                        "search_scenario_evals"
                    ]
                ) != EXPECTED_SEARCH_EVALS:

                    raise RuntimeError(
                        f"Budget mismatch: "
                        f"day={day}, rep={rep}, "
                        f"method={method}"
                    )

                if int(
                    z[
                        "search_evaluated_candidates"
                    ]
                ) != EXPECTED_CANDIDATES:

                    raise RuntimeError(
                        f"Candidate mismatch: "
                        f"day={day}, rep={rep}, "
                        f"method={method}"
                    )

            all_results.append(
                df
            )

            embedded_contrasts.append(
                pd.read_csv(
                    contrast_file
                )
            )

    all_df = pd.concat(
        all_results,
        ignore_index=True,
    )

    if len(all_df) != 81:

        raise RuntimeError(
            f"Expected 81 raw method rows; "
            f"found {len(all_df)}"
        )

    all_df.to_csv(
        root
        /
        "R4E1_ALL_RAW_RESULTS.csv",
        index=False,
    )

    # ========================================================
    # 2. RECONSTRUCT REPLICATE CONTRASTS
    # ========================================================

    rep_rows = []

    for day in DAYS:

        for rep in REPLICATES:

            x = (
                all_df[
                    (
                        all_df["day"]
                        ==
                        day
                    )
                    &
                    (
                        all_df[
                            "replicate"
                        ]
                        ==
                        rep
                    )
                ]
                .set_index(
                    "method"
                )
            )

            rep_rows.append({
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

                "tail_gain_OR_minus_ALNSCVAR":
                    float(
                        x.loc[
                            "OR-Tools",
                            "tard_cvar95",
                        ]
                        -
                        x.loc[
                            "ALNS-CVaR",
                            "tard_cvar95",
                        ]
                    ),
            })

    rep_contrasts = pd.DataFrame(
        rep_rows
    )

    rep_contrasts.to_csv(
        root
        /
        "R4E1_REPLICATE_CONTRASTS.csv",
        index=False,
    )

    # ========================================================
    # 3. RECONSTRUCTION GATE AGAINST RUNNER OUTPUT
    # ========================================================

    embedded = (
        pd.concat(
            embedded_contrasts,
            ignore_index=True,
        )
        .sort_values(
            ["day", "replicate"]
        )
        .reset_index(
            drop=True
        )
    )

    reconstructed = (
        rep_contrasts
        .sort_values(
            ["day", "replicate"]
        )
        .reset_index(
            drop=True
        )
    )

    check_cols = [
        "Jcvar_gain_mean_minus_cvar",
        "tail_gain_mean_minus_cvar",
        "Jmean_gain_OR_minus_ALNSMean",
        "Jcvar_gain_OR_minus_ALNSCVAR",
    ]

    max_reconstruction_error = 0.0

    for col in check_cols:

        err = float(
            np.max(
                np.abs(
                    embedded[col]
                    .to_numpy(float)
                    -
                    reconstructed[col]
                    .to_numpy(float)
                )
            )
        )

        max_reconstruction_error = max(
            max_reconstruction_error,
            err,
        )

    reconstruction_pass = (
        max_reconstruction_error
        <=
        1e-12
    )

    if not reconstruction_pass:

        raise RuntimeError(
            "Contrast reconstruction "
            f"failed: "
            f"{max_reconstruction_error}"
        )

    # ========================================================
    # 4. DAY IS THE INFERENCE UNIT
    # Average the 3 replicates BEFORE cross-day inference.
    # ========================================================

    day_contrasts = (
        rep_contrasts
        .groupby(
            "day",
            as_index=False,
        )
        .agg(
            Jcvar_gain_mean_minus_cvar=(
                "Jcvar_gain_mean_minus_cvar",
                "mean",
            ),

            Jcvar_gain_within_day_sd=(
                "Jcvar_gain_mean_minus_cvar",
                "std",
            ),

            tail_gain_mean_minus_cvar=(
                "tail_gain_mean_minus_cvar",
                "mean",
            ),

            tail_gain_within_day_sd=(
                "tail_gain_mean_minus_cvar",
                "std",
            ),

            Jmean_gain_OR_minus_ALNSMean=(
                "Jmean_gain_OR_minus_ALNSMean",
                "mean",
            ),

            Jcvar_gain_OR_minus_ALNSCVAR=(
                "Jcvar_gain_OR_minus_ALNSCVAR",
                "mean",
            ),

            tail_gain_OR_minus_ALNSCVAR=(
                "tail_gain_OR_minus_ALNSCVAR",
                "mean",
            ),
        )
    )

    day_contrasts.to_csv(
        root
        /
        "R4E1_DAY_LEVEL_CONTRASTS.csv",
        index=False,
    )

    # ========================================================
    # 5. DAY-LEVEL METHOD MEANS
    # ========================================================

    day_method = (
        all_df
        .groupby(
            [
                "day",
                "method",
            ],
            as_index=False,
        )
        .agg(
            n_customers=(
                "n_customers",
                "first",
            ),

            distance_km=(
                "distance_km",
                "mean",
            ),

            tard_mean=(
                "tard_mean",
                "mean",
            ),

            tard_cvar95=(
                "tard_cvar95",
                "mean",
            ),

            on_time_mean=(
                "on_time_mean",
                "mean",
            ),

            J_mean_test=(
                "J_mean_test",
                "mean",
            ),

            J_cvar_test=(
                "J_cvar_test",
                "mean",
            ),

            search_runtime_s=(
                "search_runtime_s",
                "mean",
            ),

            external_wall_s=(
                "external_wall_s",
                "mean",
            ),
        )
    )

    day_method.to_csv(
        root
        /
        "R4E1_DAY_METHOD_MEANS.csv",
        index=False,
    )

    # ========================================================
    # 6. PRE-SPECIFIED CROSS-DAY STATISTICS
    # ========================================================

    specs = [
        (
            "PRIMARY: J_CVaR gain ALNS-Mean - ALNS-CVaR",
            "Jcvar_gain_mean_minus_cvar",
            (
                "Positive = lower aligned J_CVaR "
                "for ALNS-CVaR."
            ),
        ),
        (
            "SECONDARY: tardiness CVaR95 gain Mean - CVaR",
            "tail_gain_mean_minus_cvar",
            (
                "Positive = lower tardiness CVaR95 "
                "for ALNS-CVaR."
            ),
        ),
        (
            "CONTROL: J_Mean gain OR - ALNS-Mean",
            "Jmean_gain_OR_minus_ALNSMean",
            (
                "Positive = lower aligned J_Mean "
                "for ALNS-Mean than frozen OR."
            ),
        ),
        (
            "CONTROL: J_CVaR gain OR - ALNS-CVaR",
            "Jcvar_gain_OR_minus_ALNSCVAR",
            (
                "Positive = lower aligned J_CVaR "
                "for ALNS-CVaR than frozen OR."
            ),
        ),
        (
            "CONTROL: tail CVaR gain OR - ALNS-CVaR",
            "tail_gain_OR_minus_ALNSCVAR",
            (
                "Positive = lower tardiness tail "
                "risk for ALNS-CVaR than frozen OR."
            ),
        ),
    ]

    stat_rows = []

    for i, (
        name,
        col,
        interpretation,
    ) in enumerate(specs):

        stat_rows.append(
            summarize(
                name,
                day_contrasts[
                    col
                ].to_numpy(float),
                BOOTSTRAP_SEED + i,
                interpretation,
            )
        )

    stats = pd.DataFrame(
        stat_rows
    )

    stats.to_csv(
        root
        /
        "R4E1_CROSSDAY_STATISTICS.csv",
        index=False,
    )

    # ========================================================
    # 7. METHOD DESCRIPTIVES — average DAYS, not raw reps
    # ========================================================

    method_agg = (
        day_method
        .groupby(
            "method",
            as_index=False,
        )
        .agg(
            n_days=(
                "day",
                "count",
            ),

            customers_mean=(
                "n_customers",
                "mean",
            ),

            distance_mean_km=(
                "distance_km",
                "mean",
            ),

            distance_sd_across_days=(
                "distance_km",
                "std",
            ),

            tard_mean_min=(
                "tard_mean",
                "mean",
            ),

            tard_mean_sd_across_days=(
                "tard_mean",
                "std",
            ),

            tard_cvar95_mean_min=(
                "tard_cvar95",
                "mean",
            ),

            tard_cvar95_sd_across_days=(
                "tard_cvar95",
                "std",
            ),

            on_time_mean=(
                "on_time_mean",
                "mean",
            ),

            J_mean=(
                "J_mean_test",
                "mean",
            ),

            J_cvar=(
                "J_cvar_test",
                "mean",
            ),

            search_runtime_mean_s=(
                "search_runtime_s",
                "mean",
            ),

            external_wall_mean_s=(
                "external_wall_s",
                "mean",
            ),
        )
    )

    method_agg.to_csv(
        root
        /
        "R4E1_METHOD_AGGREGATES.csv",
        index=False,
    )

    # ========================================================
    # 8. INDIVIDUAL-REPLICATE SIGN COUNTS: DESCRIPTIVE ONLY
    # ========================================================

    rep_signs = []

    for col in (
        "Jcvar_gain_mean_minus_cvar",
        "tail_gain_mean_minus_cvar",
    ):

        w, t, l = sign_counts(
            rep_contrasts[col]
            .to_numpy(float)
        )

        rep_signs.append({
            "contrast":
                col,

            "n_replicates":
                len(rep_contrasts),

            "positive_replicates":
                w,

            "ties":
                t,

            "negative_replicates":
                l,

            "note":
                (
                    "Descriptive only; replicates "
                    "are not the cross-day "
                    "inference unit."
                ),
        })

    rep_signs = pd.DataFrame(
        rep_signs
    )

    rep_signs.to_csv(
        root
        /
        "R4E1_REPLICATE_SIGN_COUNTS_DESCRIPTIVE.csv",
        index=False,
    )

    # ========================================================
    # 9. REPORT
    # ========================================================

    report = {
        "stage":
            "R4-E1 nominal cross-day aggregate analysis",

        "days":
            list(DAYS),

        "replicates_per_day":
            len(REPLICATES),

        "raw_method_rows":
            len(all_df),

        "crossday_inference_unit":
            "day",

        "crossday_n":
            len(DAYS),

        "bootstrap_B":
            BOOTSTRAP_B,

        "bootstrap_seed":
            BOOTSTRAP_SEED,

        "primary_contrast":
            (
                "Day-level mean across 3 replicates "
                "of J_CVaR(ALNS-Mean) - "
                "J_CVaR(ALNS-CVaR)."
            ),

        "secondary_contrast":
            (
                "Day-level mean across 3 replicates "
                "of tardiness CVaR95(ALNS-Mean) - "
                "tardiness CVaR95(ALNS-CVaR)."
            ),

        "structural_gate":
            True,

        "frozen_initial_route_gate":
            True,

        "budget_gate":
            True,

        "contrast_reconstruction_pass":
            bool(
                reconstruction_pass
            ),

        "max_contrast_reconstruction_error":
            float(
                max_reconstruction_error
            ),

        "overall_pass":
            True,
    }

    (
        root
        /
        "R4E1_ANALYSIS_REPORT.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
        )
    )

    # ========================================================
    # CONSOLE
    # ========================================================

    print(
        "=" * 82
    )

    print(
        "R4-E1 NOMINAL CROSS-DAY AGGREGATE ANALYSIS"
    )

    print(
        "=" * 82
    )

    print(
        "27 replicate runs          : PASS"
    )

    print(
        "Frozen initial-route gate  : PASS"
    )

    print(
        "Search-budget gate         : PASS"
    )

    print(
        "Contrast reconstruction    : PASS"
    )

    print(
        "max reconstruction error   : "
        f"{max_reconstruction_error:.3e}"
    )

    print()

    print(
        "DAY-LEVEL CONTRASTS "
        "(3 replicates averaged first)"
    )

    print(
        day_contrasts[
            [
                "day",
                "Jcvar_gain_mean_minus_cvar",
                "Jcvar_gain_within_day_sd",
                "tail_gain_mean_minus_cvar",
                "tail_gain_within_day_sd",
            ]
        ].to_string(
            index=False
        )
    )

    print()

    print(
        "CROSS-DAY INFERENCE (n=9 DAYS)"
    )

    print(
        stats[
            [
                "contrast",
                "mean",
                "sd",
                "median",
                "ci95_boot_lo",
                "ci95_boot_hi",
                "exact_signflip_p",
                "positive_days",
                "ties",
                "negative_days",
            ]
        ].to_string(
            index=False
        )
    )

    print()

    print(
        "METHOD DESCRIPTIVES"
    )

    print(
        method_agg[
            [
                "method",
                "distance_mean_km",
                "tard_mean_min",
                "tard_cvar95_mean_min",
                "on_time_mean",
                "J_mean",
                "J_cvar",
                "external_wall_mean_s",
            ]
        ].to_string(
            index=False
        )
    )

    print()

    print(
        "REPLICATE SIGNS — DESCRIPTIVE ONLY"
    )

    print(
        rep_signs.to_string(
            index=False
        )
    )

    print()

    print(
        "=" * 82
    )

    print(
        "R4-E1 AGGREGATE ANALYSIS: PASS"
    )

    print(
        "=" * 82
    )


if __name__ == "__main__":
    main()
