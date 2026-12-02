from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


TARGET_DAYS = tuple(range(2, 10))
SOURCE_REPS = tuple(range(1, 11))

METHODS = (
    "RL-FF-Mean",
    "RL-GRU-Mean",
    "Uniform-Mean",
    "RL-FF-CVaR",
    "RL-GRU-CVaR",
    "Uniform-CVaR",
)

EXPECTED_CANDIDATES = 250
EXPECTED_EVALS = 25100

BOOTSTRAP_B = 100_000
BOOTSTRAP_SEED = 20260905


PRIMARY = (
    (
        "FF_Mean_RL_minus_Uniform",
        "FF Mean: RL - Uniform",
    ),
    (
        "GRU_Mean_RL_minus_Uniform",
        "GRU Mean: RL - Uniform",
    ),
    (
        "FF_CVaR_RL_minus_Uniform",
        "FF CVaR: RL - Uniform",
    ),
    (
        "GRU_CVaR_RL_minus_Uniform",
        "GRU CVaR: RL - Uniform",
    ),
)


SECONDARY = (
    (
        "GRU_minus_FF_Mean",
        "Mean: GRU - FF",
    ),
    (
        "GRU_minus_FF_CVaR",
        "CVaR: GRU - FF",
    ),
)


def exact_signflip_p(x):

    x = np.asarray(x, dtype=float)

    observed = abs(
        float(x.mean())
    )

    vals = []

    for signs in itertools.product(
        (-1.0, 1.0),
        repeat=len(x),
    ):

        s = np.asarray(
            signs,
            dtype=float,
        )

        vals.append(
            abs(
                float(
                    np.mean(
                        s * x
                    )
                )
            )
        )

    vals = np.asarray(
        vals,
        dtype=float,
    )

    return float(
        np.mean(
            vals
            >=
            observed - 1e-15
        )
    )


def bootstrap_ci(
    x,
    seed,
):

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

    return (
        float(lo),
        float(hi),
    )


def sign_counts(x):

    x = np.asarray(
        x,
        dtype=float,
    )

    tol = 1e-12

    return {
        "negative":
            int(
                np.sum(
                    x < -tol
                )
            ),

        "ties":
            int(
                np.sum(
                    np.abs(x)
                    <=
                    tol
                )
            ),

        "positive":
            int(
                np.sum(
                    x > tol
                )
            ),
    }


def holm_adjust(
    pvalues,
):

    names = list(
        pvalues.keys()
    )

    ordered = sorted(
        names,
        key=lambda k:
            pvalues[k],
    )

    m = len(
        ordered
    )

    adjusted = {}

    running = 0.0

    for rank, name in enumerate(
        ordered
    ):

        raw = float(
            pvalues[name]
        )

        candidate = (
            (m - rank)
            *
            raw
        )

        running = max(
            running,
            candidate,
        )

        adjusted[name] = min(
            1.0,
            running,
        )

    return adjusted


def summarize(
    key,
    label,
    x,
    seed,
):

    x = np.asarray(
        x,
        dtype=float,
    )

    lo, hi = bootstrap_ci(
        x,
        seed,
    )

    signs = sign_counts(
        x
    )

    return {
        "contrast":
            key,

        "label":
            label,

        "n_target_days":
            len(x),

        "mean":
            float(
                x.mean()
            ),

        "sd":
            float(
                x.std(ddof=1)
            ),

        "median":
            float(
                np.median(x)
            ),

        "min":
            float(
                x.min()
            ),

        "max":
            float(
                x.max()
            ),

        "ci95_boot_lo":
            lo,

        "ci95_boot_hi":
            hi,

        "exact_signflip_p":
            exact_signflip_p(
                x
            ),

        "negative_days_RL_or_GRU_better":
            signs[
                "negative"
            ],

        "ties":
            signs[
                "ties"
            ],

        "positive_days_RL_or_GRU_worse":
            signs[
                "positive"
            ],
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        default=(
            "R4E2_ZERO_SHOT_TRANSFER_OUTPUT"
        ),
    )

    args = parser.parse_args()

    root = Path(
        args.root
    )

    raw_summary = []
    raw_contrasts = []

    # ========================================================
    # 1. LOAD + STRUCTURAL GATES
    # ========================================================

    for day in TARGET_DAYS:

        for source in SOURCE_REPS:

            d = (
                root
                /
                f"day_{day:02d}"
                /
                f"source_{source:02d}"
            )

            summary_file = (
                d / "summary.csv"
            )

            contrast_file = (
                d / "contrasts.csv"
            )

            report_file = (
                d / "report.json"
            )

            for f in (
                summary_file,
                contrast_file,
                report_file,
            ):

                if not f.exists():
                    raise FileNotFoundError(
                        f
                    )

            report = json.loads(
                report_file.read_text()
            )

            required_false = (
                "target_training",
                "target_validation",
                "target_checkpoint_selection",
                "target_gradient_updates",
            )

            if not report.get(
                "overall_pass",
                False,
            ):
                raise RuntimeError(
                    f"Report FAIL: {d}"
                )

            if not report.get(
                "search_budget_pass",
                False,
            ):
                raise RuntimeError(
                    f"Budget FAIL: {d}"
                )

            if not report.get(
                "all_learned_weights_unchanged",
                False,
            ):
                raise RuntimeError(
                    f"Weights changed: {d}"
                )

            for key in required_false:

                if report.get(key) is not False:

                    raise RuntimeError(
                        f"{key} gate failed: {d}"
                    )

            s = pd.read_csv(
                summary_file
            )

            if len(s) != 6:

                raise RuntimeError(
                    f"Expected 6 methods: {d}"
                )

            if set(
                s["method"]
            ) != set(
                METHODS
            ):

                raise RuntimeError(
                    f"Method set mismatch: {d}"
                )

            for method in METHODS:

                z = s[
                    s["method"]
                    ==
                    method
                ].iloc[0]

                if int(
                    z[
                        "search_scenario_evals"
                    ]
                ) != EXPECTED_EVALS:

                    raise RuntimeError(
                        f"Search eval mismatch: "
                        f"{d} {method}"
                    )

                if int(
                    z[
                        "search_evaluated_candidates"
                    ]
                ) != EXPECTED_CANDIDATES:

                    raise RuntimeError(
                        f"Candidate mismatch: "
                        f"{d} {method}"
                    )

            raw_summary.append(
                s
            )

            raw_contrasts.append(
                pd.read_csv(
                    contrast_file
                )
            )

    all_summary = pd.concat(
        raw_summary,
        ignore_index=True,
    )

    all_contrasts_embedded = (
        pd.concat(
            raw_contrasts,
            ignore_index=True,
        )
    )

    if len(all_summary) != 480:

        raise RuntimeError(
            f"Expected 480 method rows, "
            f"found {len(all_summary)}"
        )

    if len(
        all_contrasts_embedded
    ) != 80:

        raise RuntimeError(
            "Expected 80 contrast rows."
        )

    all_summary.to_csv(
        root
        /
        "R4E2_ALL_RAW_RESULTS.csv",
        index=False,
    )

    # ========================================================
    # 2. RECONSTRUCT ALL CONTRASTS FROM SUMMARY
    # ========================================================

    rows = []

    for day in TARGET_DAYS:

        for source in SOURCE_REPS:

            x = (
                all_summary[
                    (
                        all_summary[
                            "target_day"
                        ]
                        ==
                        day
                    )
                    &
                    (
                        all_summary[
                            "source_replicate"
                        ]
                        ==
                        source
                    )
                ]
                .set_index(
                    "method"
                )
            )

            rows.append({
                "target_day":
                    day,

                "source_replicate":
                    source,

                "FF_Mean_RL_minus_Uniform":
                    float(
                        x.loc[
                            "RL-FF-Mean",
                            "J_aligned",
                        ]
                        -
                        x.loc[
                            "Uniform-Mean",
                            "J_aligned",
                        ]
                    ),

                "GRU_Mean_RL_minus_Uniform":
                    float(
                        x.loc[
                            "RL-GRU-Mean",
                            "J_aligned",
                        ]
                        -
                        x.loc[
                            "Uniform-Mean",
                            "J_aligned",
                        ]
                    ),

                "FF_CVaR_RL_minus_Uniform":
                    float(
                        x.loc[
                            "RL-FF-CVaR",
                            "J_aligned",
                        ]
                        -
                        x.loc[
                            "Uniform-CVaR",
                            "J_aligned",
                        ]
                    ),

                "GRU_CVaR_RL_minus_Uniform":
                    float(
                        x.loc[
                            "RL-GRU-CVaR",
                            "J_aligned",
                        ]
                        -
                        x.loc[
                            "Uniform-CVaR",
                            "J_aligned",
                        ]
                    ),

                "GRU_minus_FF_Mean":
                    float(
                        x.loc[
                            "RL-GRU-Mean",
                            "J_aligned",
                        ]
                        -
                        x.loc[
                            "RL-FF-Mean",
                            "J_aligned",
                        ]
                    ),

                "GRU_minus_FF_CVaR":
                    float(
                        x.loc[
                            "RL-GRU-CVaR",
                            "J_aligned",
                        ]
                        -
                        x.loc[
                            "RL-FF-CVaR",
                            "J_aligned",
                        ]
                    ),
            })

    reconstructed = pd.DataFrame(
        rows
    )

    reconstructed.to_csv(
        root
        /
        "R4E2_SOURCE_LEVEL_CONTRASTS.csv",
        index=False,
    )

    # ========================================================
    # 3. CONTRAST RECONSTRUCTION GATE
    # ========================================================

    embedded = (
        all_contrasts_embedded
        .sort_values(
            [
                "target_day",
                "source_replicate",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    recon = (
        reconstructed
        .sort_values(
            [
                "target_day",
                "source_replicate",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    contrast_cols = [
        x[0]
        for x in PRIMARY
    ] + [
        x[0]
        for x in SECONDARY
    ]

    max_error = 0.0

    for col in contrast_cols:

        err = float(
            np.max(
                np.abs(
                    embedded[col]
                    .to_numpy(float)
                    -
                    recon[col]
                    .to_numpy(float)
                )
            )
        )

        max_error = max(
            max_error,
            err,
        )

    if max_error > 1e-12:

        raise RuntimeError(
            "Contrast reconstruction failed: "
            f"{max_error}"
        )

    # ========================================================
    # 4. TARGET DAY IS THE INFERENCE UNIT
    # Average 10 source checkpoints first.
    # ========================================================

    aggregations = {}

    for col in contrast_cols:

        aggregations[
            col
        ] = (
            col,
            "mean",
        )

        aggregations[
            col + "_within_day_sd"
        ] = (
            col,
            "std",
        )

    day_level = (
        reconstructed
        .groupby(
            "target_day",
            as_index=False,
        )
        .agg(
            **aggregations
        )
    )

    day_level.to_csv(
        root
        /
        "R4E2_DAY_LEVEL_CONTRASTS.csv",
        index=False,
    )

    # ========================================================
    # 5. CO-PRIMARY STATISTICS
    # ========================================================

    primary_rows = []

    pvalues = {}

    for i, (
        key,
        label,
    ) in enumerate(PRIMARY):

        z = summarize(
            key,
            label,
            day_level[
                key
            ].to_numpy(float),
            BOOTSTRAP_SEED + i,
        )

        pvalues[key] = (
            z[
                "exact_signflip_p"
            ]
        )

        primary_rows.append(
            z
        )

    holm = holm_adjust(
        pvalues
    )

    for row in primary_rows:

        row[
            "holm_adjusted_p"
        ] = holm[
            row["contrast"]
        ]

        row[
            "significant_after_holm_0p05"
        ] = bool(
            row[
                "holm_adjusted_p"
            ]
            <
            0.05
        )

    primary_stats = pd.DataFrame(
        primary_rows
    )

    primary_stats.to_csv(
        root
        /
        "R4E2_PRIMARY_CROSSDAY_STATISTICS.csv",
        index=False,
    )

    # ========================================================
    # 6. SECONDARY ARCHITECTURE CONTRASTS
    # ========================================================

    secondary_rows = []

    for i, (
        key,
        label,
    ) in enumerate(SECONDARY):

        secondary_rows.append(
            summarize(
                key,
                label,
                day_level[
                    key
                ].to_numpy(float),
                BOOTSTRAP_SEED
                +
                100
                +
                i,
            )
        )

    secondary_stats = pd.DataFrame(
        secondary_rows
    )

    secondary_stats.to_csv(
        root
        /
        "R4E2_SECONDARY_ARCHITECTURE_STATISTICS.csv",
        index=False,
    )

    # ========================================================
    # 7. METHOD DESCRIPTIVES
    # Average source checkpoints within target day first.
    # ========================================================

    day_method = (
        all_summary
        .groupby(
            [
                "target_day",
                "method",
            ],
            as_index=False,
        )
        .agg(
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

            J_aligned=(
                "J_aligned",
                "mean",
            ),

            search_runtime_s=(
                "search_runtime_s",
                "mean",
            ),
        )
    )

    day_method.to_csv(
        root
        /
        "R4E2_DAY_METHOD_MEANS.csv",
        index=False,
    )

    method_agg = (
        day_method
        .groupby(
            "method",
            as_index=False,
        )
        .agg(
            n_target_days=(
                "target_day",
                "count",
            ),

            distance_mean_km=(
                "distance_km",
                "mean",
            ),

            tard_mean_min=(
                "tard_mean",
                "mean",
            ),

            tard_cvar95_mean_min=(
                "tard_cvar95",
                "mean",
            ),

            on_time_mean=(
                "on_time_mean",
                "mean",
            ),

            J_aligned_mean=(
                "J_aligned",
                "mean",
            ),

            search_runtime_mean_s=(
                "search_runtime_s",
                "mean",
            ),
        )
    )

    method_agg.to_csv(
        root
        /
        "R4E2_METHOD_AGGREGATES.csv",
        index=False,
    )

    # ========================================================
    # 8. SOURCE-CHECKPOINT SIGNS — DESCRIPTIVE ONLY
    # ========================================================

    sign_rows = []

    for key, label in (
        PRIMARY
        +
        SECONDARY
    ):

        signs = sign_counts(
            reconstructed[
                key
            ].to_numpy(float)
        )

        sign_rows.append({
            "contrast":
                key,

            "label":
                label,

            "n_source_target_combinations":
                80,

            "negative":
                signs[
                    "negative"
                ],

            "ties":
                signs[
                    "ties"
                ],

            "positive":
                signs[
                    "positive"
                ],

            "note":
                (
                    "Descriptive only. "
                    "The cross-instance "
                    "inference unit is target day."
                ),
        })

    sign_df = pd.DataFrame(
        sign_rows
    )

    sign_df.to_csv(
        root
        /
        "R4E2_SOURCE_LEVEL_SIGN_COUNTS_DESCRIPTIVE.csv",
        index=False,
    )

    # ========================================================
    # 9. REPORT
    # ========================================================

    report = {
        "stage":
            (
                "R4-E2 zero-shot RL "
                "cross-day aggregate analysis"
            ),

        "source_training_day":
            1,

        "target_days":
            list(
                TARGET_DAYS
            ),

        "source_checkpoints_per_target":
            10,

        "raw_transfer_units":
            80,

        "raw_method_rows":
            480,

        "target_training":
            False,

        "target_validation":
            False,

        "target_checkpoint_selection":
            False,

        "target_gradient_updates":
            False,

        "weights_immutability_gate":
            True,

        "search_budget_gate":
            True,

        "contrast_reconstruction_pass":
            True,

        "max_contrast_reconstruction_error":
            float(
                max_error
            ),

        "crossday_inference_unit":
            "target day",

        "crossday_n":
            8,

        "bootstrap_B":
            BOOTSTRAP_B,

        "bootstrap_seed":
            BOOTSTRAP_SEED,

        "multiplicity":
            (
                "Holm adjustment across "
                "four co-primary exact "
                "sign-flip tests."
            ),

        "primary_direction":
            (
                "Negative RL-Uniform "
                "contrast favors learned RL."
            ),

        "overall_pass":
            True,
    }

    (
        root
        /
        "R4E2_ANALYSIS_REPORT.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
        )
    )

    # ========================================================
    # 10. CONSOLE
    # ========================================================

    print(
        "=" * 90
    )

    print(
        "R4-E2 ZERO-SHOT RL CROSS-DAY "
        "AGGREGATE ANALYSIS"
    )

    print(
        "=" * 90
    )

    print(
        "Transfer units             : 80/80 PASS"
    )

    print(
        "Target training            : NONE"
    )

    print(
        "Target validation          : NONE"
    )

    print(
        "Target checkpoint selection: NONE"
    )

    print(
        "Target gradient updates    : NONE"
    )

    print(
        "Weight immutability        : PASS"
    )

    print(
        "Search-budget gate         : PASS"
    )

    print(
        "Contrast reconstruction    : PASS"
    )

    print(
        "max reconstruction error   : "
        f"{max_error:.3e}"
    )

    print()

    print(
        "DAY-LEVEL CONTRASTS "
        "(10 source checkpoints averaged first)"
    )

    print(
        day_level[
            [
                "target_day",
                "FF_Mean_RL_minus_Uniform",
                "GRU_Mean_RL_minus_Uniform",
                "FF_CVaR_RL_minus_Uniform",
                "GRU_CVaR_RL_minus_Uniform",
                "GRU_minus_FF_Mean",
                "GRU_minus_FF_CVaR",
            ]
        ].to_string(
            index=False
        )
    )

    print()

    print(
        "CO-PRIMARY CROSS-DAY TESTS "
        "(n=8 target days; negative favors RL)"
    )

    print(
        primary_stats[
            [
                "label",
                "mean",
                "sd",
                "median",
                "ci95_boot_lo",
                "ci95_boot_hi",
                "exact_signflip_p",
                "holm_adjusted_p",
                "negative_days_RL_or_GRU_better",
                "ties",
                "positive_days_RL_or_GRU_worse",
            ]
        ].to_string(
            index=False
        )
    )

    print()

    print(
        "SECONDARY ARCHITECTURE TESTS "
        "(negative favors GRU)"
    )

    print(
        secondary_stats[
            [
                "label",
                "mean",
                "sd",
                "median",
                "ci95_boot_lo",
                "ci95_boot_hi",
                "exact_signflip_p",
                "negative_days_RL_or_GRU_better",
                "ties",
                "positive_days_RL_or_GRU_worse",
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
        method_agg.to_string(
            index=False
        )
    )

    print()

    print(
        "=" * 90
    )

    print(
        "R4-E2 AGGREGATE ANALYSIS: PASS"
    )

    print(
        "=" * 90
    )


if __name__ == "__main__":
    main()
