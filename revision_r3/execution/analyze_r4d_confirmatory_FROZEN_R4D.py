from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


N_REPLICATES = 10
BOOTSTRAP_B = 100_000
BOOTSTRAP_SEED = 20260905

ETAS = (
    0.00,
    0.35,
    0.70,
)

METHODS = (
    "OR-Tools",
    "ALNS-Mean",
    "ALNS-CVaR",
)

EXPECTED_SEARCH_EVALS = 25_100
EXPECTED_CANDIDATES = 250


def bootstrap_mean_ci(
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

    means = (
        x[idx]
        .mean(axis=1)
    )

    lo, hi = np.quantile(
        means,
        [
            0.025,
            0.975,
        ],
    )

    return (
        float(lo),
        float(hi),
    )


def exact_signflip_p(
    x,
):

    x = np.asarray(
        x,
        dtype=float,
    )

    obs = abs(
        float(
            x.mean()
        )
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
            obs - 1e-15
        )
    )


def wins_ties_losses(
    x,
    positive_is_win=True,
    tol=1e-12,
):

    x = np.asarray(
        x,
        dtype=float,
    )

    pos = int(
        np.sum(
            x > tol
        )
    )

    neg = int(
        np.sum(
            x < -tol
        )
    )

    ties = int(
        len(x)
        -
        pos
        -
        neg
    )

    if positive_is_win:
        return (
            pos,
            ties,
            neg,
        )

    return (
        neg,
        ties,
        pos,
    )


def summarize_contrast(
    name,
    values,
    seed,
    positive_interpretation,
):

    values = np.asarray(
        values,
        dtype=float,
    )

    ci_lo, ci_hi = (
        bootstrap_mean_ci(
            values,
            seed,
        )
    )

    p = exact_signflip_p(
        values
    )

    wins, ties, losses = (
        wins_ties_losses(
            values,
            positive_is_win=True,
        )
    )

    return {
        "contrast":
            name,

        "n":
            len(values),

        "mean":
            float(
                values.mean()
            ),

        "sd":
            float(
                values.std(
                    ddof=1
                )
            ),

        "median":
            float(
                np.median(
                    values
                )
            ),

        "ci95_boot_lo":
            ci_lo,

        "ci95_boot_hi":
            ci_hi,

        "exact_signflip_p":
            p,

        "positive_replicates":
            wins,

        "ties":
            ties,

        "negative_replicates":
            losses,

        "positive_interpretation":
            positive_interpretation,
    }


def row_at(
    df,
    rep,
    eta,
    method,
):

    z = df[
        (df["replicate"] == rep)
        &
        np.isclose(
            df["eta"],
            eta,
            atol=1e-15,
            rtol=0.0,
        )
        &
        (
            df["method"]
            ==
            method
        )
    ]

    if len(z) != 1:
        raise RuntimeError(
            f"Expected one row: "
            f"rep={rep}, eta={eta}, "
            f"method={method}; "
            f"found={len(z)}"
        )

    return z.iloc[0]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        default=(
            "R4D_CONFIRMATORY_MULTISEED_OUTPUT"
        ),
    )

    args = parser.parse_args()

    root = Path(
        args.root
    )

    summaries = []
    reported_contrasts = []

    # ========================================================
    # Load and validate all 10 replicates
    # ========================================================

    for rep in range(
        1,
        N_REPLICATES + 1,
    ):

        rep_dir = (
            root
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

        for path in (
            summary_file,
            contrast_file,
            report_file,
        ):

            if not path.exists():
                raise FileNotFoundError(
                    path
                )

        df = pd.read_csv(
            summary_file
        )

        if len(df) != 9:
            raise RuntimeError(
                f"Replicate {rep}: "
                f"expected 9 rows, "
                f"found {len(df)}."
            )

        report = json.loads(
            report_file.read_text()
        )

        if not report.get(
            "overall_pass",
            False,
        ):
            raise RuntimeError(
                f"Replicate {rep} report not PASS."
            )

        if not (
            report.get(
                "crn_search_pass",
                False,
            )
            and
            report.get(
                "crn_test_pass",
                False,
            )
        ):
            raise RuntimeError(
                f"Replicate {rep}: CRN gate failed."
            )

        # Exact structural budget gate.
        for eta in ETAS:

            for method in (
                "ALNS-Mean",
                "ALNS-CVaR",
            ):

                row = df[
                    np.isclose(
                        df["eta"],
                        eta,
                        atol=1e-15,
                        rtol=0.0,
                    )
                    &
                    (
                        df["method"]
                        ==
                        method
                    )
                ].iloc[0]

                if int(
                    row[
                        "search_scenario_evals"
                    ]
                ) != EXPECTED_SEARCH_EVALS:
                    raise RuntimeError(
                        f"Budget failure rep={rep} "
                        f"eta={eta} method={method}"
                    )

                if int(
                    row[
                        "search_evaluated_candidates"
                    ]
                ) != EXPECTED_CANDIDATES:
                    raise RuntimeError(
                        f"Candidate failure rep={rep} "
                        f"eta={eta} method={method}"
                    )

        summaries.append(
            df
        )

        reported_contrasts.append(
            pd.read_csv(
                contrast_file
            )
        )

    all_df = pd.concat(
        summaries,
        ignore_index=True,
    )

    all_df.to_csv(
        root
        /
        "R4D_ALL_RAW_RESULTS.csv",
        index=False,
    )

    # ========================================================
    # Reconstruct all contrasts independently
    # ========================================================

    raw_rows = []

    for rep in range(
        1,
        N_REPLICATES + 1,
    ):

        or0 = row_at(
            all_df,
            rep,
            0.00,
            "OR-Tools",
        )

        or35 = row_at(
            all_df,
            rep,
            0.35,
            "OR-Tools",
        )

        or70 = row_at(
            all_df,
            rep,
            0.70,
            "OR-Tools",
        )

        gain_J = {}
        gain_tail = {}

        for eta in ETAS:

            mean = row_at(
                all_df,
                rep,
                eta,
                "ALNS-Mean",
            )

            cvar = row_at(
                all_df,
                rep,
                eta,
                "ALNS-CVaR",
            )

            gain_J[eta] = float(
                mean[
                    "J_cvar_test"
                ]
                -
                cvar[
                    "J_cvar_test"
                ]
            )

            gain_tail[eta] = float(
                mean[
                    "tard_cvar95"
                ]
                -
                cvar[
                    "tard_cvar95"
                ]
            )

        raw_rows.append({
            "replicate":
                rep,

            # PRIMARY C1
            "C1_OR_CVaR_eta70_minus_eta0":
                float(
                    or70[
                        "tard_cvar95"
                    ]
                    -
                    or0[
                        "tard_cvar95"
                    ]
                ),

            # Secondary environmental contrast
            "OR_mean_eta70_minus_eta0":
                float(
                    or70[
                        "tard_mean"
                    ]
                    -
                    or0[
                        "tard_mean"
                    ]
                ),

            "OR_CVaR_eta035_minus_eta0":
                float(
                    or35[
                        "tard_cvar95"
                    ]
                    -
                    or0[
                        "tard_cvar95"
                    ]
                ),

            "OR_multiplier_eta70_minus_eta0":
                float(
                    or70[
                        "route_sampled_multiplier_mean"
                    ]
                    -
                    or0[
                        "route_sampled_multiplier_mean"
                    ]
                ),

            "G_eta0":
                gain_J[
                    0.00
                ],

            "G_eta035":
                gain_J[
                    0.35
                ],

            "G_eta070":
                gain_J[
                    0.70
                ],

            # PRIMARY C2
            "C2_interaction_G70_minus_G0":
                float(
                    gain_J[
                        0.70
                    ]
                    -
                    gain_J[
                        0.00
                    ]
                ),

            "interaction_G035_minus_G0":
                float(
                    gain_J[
                        0.35
                    ]
                    -
                    gain_J[
                        0.00
                    ]
                ),

            "tail_gain_eta0":
                gain_tail[
                    0.00
                ],

            "tail_gain_eta035":
                gain_tail[
                    0.35
                ],

            "tail_gain_eta070":
                gain_tail[
                    0.70
                ],

            "tail_gain_interaction_70_minus_0":
                float(
                    gain_tail[
                        0.70
                    ]
                    -
                    gain_tail[
                        0.00
                    ]
                ),
        })

    raw = pd.DataFrame(
        raw_rows
    )

    raw.to_csv(
        root
        /
        "R4D_PAIRED_CONTRASTS_RAW.csv",
        index=False,
    )

    # ========================================================
    # Check replicate-written contrasts against independent
    # reconstruction.
    # ========================================================

    embedded = pd.concat(
        reported_contrasts,
        ignore_index=True,
    ).sort_values(
        "replicate"
    ).reset_index(
        drop=True
    )

    check_cols = [
        "C1_OR_CVaR_eta70_minus_eta0",
        "OR_mean_eta70_minus_eta0",
        "G_eta0",
        "G_eta035",
        "G_eta070",
        "C2_interaction_G70_minus_G0",
        "tail_gain_eta0",
        "tail_gain_eta035",
        "tail_gain_eta070",
        "tail_gain_interaction_70_minus_0",
    ]

    max_reconstruction_error = 0.0

    for col in check_cols:

        err = float(
            np.max(
                np.abs(
                    embedded[col]
                    .to_numpy(float)
                    -
                    raw[col]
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
            "Contrast reconstruction gate failed: "
            f"{max_reconstruction_error}"
        )

    # ========================================================
    # Confirmatory statistics
    # ========================================================

    specs = [
        (
            "PRIMARY C1: OR CVaR eta=.70 - eta=0",
            "C1_OR_CVaR_eta70_minus_eta0",
            (
                "Positive = stronger persistence "
                "increases tail risk for the fixed route."
            ),
        ),
        (
            "PRIMARY C2: [G(.70)-G(0)]",
            "C2_interaction_G70_minus_G0",
            (
                "Positive = stronger persistence "
                "increases the aligned-objective value "
                "of ALNS-CVaR relative to ALNS-Mean."
            ),
        ),
        (
            "OR mean tardiness eta=.70 - eta=0",
            "OR_mean_eta70_minus_eta0",
            (
                "Positive = stronger persistence "
                "increases mean tardiness."
            ),
        ),
        (
            "OR CVaR eta=.35 - eta=0",
            "OR_CVaR_eta035_minus_eta0",
            (
                "Positive = nominal persistence "
                "increases fixed-route tail risk."
            ),
        ),
        (
            "G eta=0",
            "G_eta0",
            (
                "Positive = ALNS-CVaR has lower "
                "test J_CVaR than ALNS-Mean."
            ),
        ),
        (
            "G eta=.35",
            "G_eta035",
            (
                "Positive = ALNS-CVaR has lower "
                "test J_CVaR than ALNS-Mean."
            ),
        ),
        (
            "G eta=.70",
            "G_eta070",
            (
                "Positive = ALNS-CVaR has lower "
                "test J_CVaR than ALNS-Mean."
            ),
        ),
        (
            "Tail-CVaR gain eta=0",
            "tail_gain_eta0",
            (
                "Positive = ALNS-CVaR has lower "
                "tardiness CVaR than ALNS-Mean."
            ),
        ),
        (
            "Tail-CVaR gain eta=.35",
            "tail_gain_eta035",
            (
                "Positive = ALNS-CVaR has lower "
                "tardiness CVaR than ALNS-Mean."
            ),
        ),
        (
            "Tail-CVaR gain eta=.70",
            "tail_gain_eta070",
            (
                "Positive = ALNS-CVaR has lower "
                "tardiness CVaR than ALNS-Mean."
            ),
        ),
        (
            "Tail-gain interaction .70 - 0",
            "tail_gain_interaction_70_minus_0",
            (
                "Positive = persistence increases "
                "the tail-risk reduction from CVaR search."
            ),
        ),
        (
            "Route multiplier .70 - 0",
            "OR_multiplier_eta70_minus_eta0",
            (
                "Near zero supports matched mean "
                "route-level exposure for the fixed route."
            ),
        ),
    ]

    stats_rows = []

    for i, (
        name,
        col,
        interpretation,
    ) in enumerate(specs):

        stats_rows.append(
            summarize_contrast(
                name,
                raw[col].to_numpy(float),
                BOOTSTRAP_SEED
                +
                i,
                interpretation,
            )
        )

    stats = pd.DataFrame(
        stats_rows
    )

    stats.to_csv(
        root
        /
        "R4D_CONFIRMATORY_STATISTICS.csv",
        index=False,
    )

    # ========================================================
    # Descriptive method aggregates
    # ========================================================

    agg = (
        all_df
        .groupby(
            [
                "eta",
                "method",
            ],
            as_index=False,
        )
        .agg(
            distance_mean=(
                "distance_km",
                "mean",
            ),

            distance_sd=(
                "distance_km",
                "std",
            ),

            tard_mean_mean=(
                "tard_mean",
                "mean",
            ),

            tard_mean_sd=(
                "tard_mean",
                "std",
            ),

            tard_cvar95_mean=(
                "tard_cvar95",
                "mean",
            ),

            tard_cvar95_sd=(
                "tard_cvar95",
                "std",
            ),

            on_time_mean=(
                "on_time_mean",
                "mean",
            ),

            J_mean_mean=(
                "J_mean_test",
                "mean",
            ),

            J_mean_sd=(
                "J_mean_test",
                "std",
            ),

            J_cvar_mean=(
                "J_cvar_test",
                "mean",
            ),

            J_cvar_sd=(
                "J_cvar_test",
                "std",
            ),

            route_multiplier_mean=(
                "route_sampled_multiplier_mean",
                "mean",
            ),

            route_multiplier_sd=(
                "route_sampled_multiplier_mean",
                "std",
            ),
        )
    )

    agg.to_csv(
        root
        /
        "R4D_METHOD_AGGREGATES.csv",
        index=False,
    )

    # ========================================================
    # Console output
    # ========================================================

    print(
        "================================================"
    )
    print(
        "R4-D CONFIRMATORY MULTISEED ANALYSIS"
    )
    print(
        "================================================"
    )

    print(
        "Replicates:",
        N_REPLICATES,
    )

    print(
        "Structural budget gate: PASS"
    )

    print(
        "Contrast reconstruction gate: PASS"
    )

    print(
        f"max reconstruction error = "
        f"{max_reconstruction_error:.3e}"
    )

    print()
    print(
        "PRE-SPECIFIED / SECONDARY CONTRASTS"
    )

    print(
        stats[
            [
                "contrast",
                "mean",
                "sd",
                "ci95_boot_lo",
                "ci95_boot_hi",
                "exact_signflip_p",
                "positive_replicates",
                "ties",
                "negative_replicates",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print(
        "METHOD AGGREGATES"
    )

    print(
        agg[
            [
                "eta",
                "method",
                "distance_mean",
                "tard_mean_mean",
                "tard_cvar95_mean",
                "J_cvar_mean",
                "route_multiplier_mean",
            ]
        ].to_string(
            index=False
        )
    )

    report = {
        "stage":
            "R4-D confirmatory multiseed analysis",

        "n_replicates":
            N_REPLICATES,

        "bootstrap_B":
            BOOTSTRAP_B,

        "bootstrap_seed":
            BOOTSTRAP_SEED,

        "primary_contrasts": [
            (
                "C1 = OR-Tools tardiness CVaR95 "
                "at eta=.70 minus eta=0."
            ),
            (
                "C2 = [J_CVaR(ALNS-Mean) - "
                "J_CVaR(ALNS-CVaR)] at eta=.70 "
                "minus the same gain at eta=0."
            ),
        ],

        "interpretation_rule": (
            "Positive C1 supports increased fixed-route "
            "tail risk under stronger persistence. "
            "Positive C2 supports increased value of "
            "CVaR-oriented search under stronger persistence. "
            "No direction is required for protocol validity."
        ),

        "structural_budget_gate":
            True,

        "contrast_reconstruction_pass":
            reconstruction_pass,

        "max_contrast_reconstruction_error":
            max_reconstruction_error,

        "overall_pass":
            True,
    }

    (
        root
        /
        "R4D_CONFIRMATORY_ANALYSIS_REPORT.json"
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
        "R4-D CONFIRMATORY ANALYSIS: PASS"
    )

    print(
        "================================================"
    )


if __name__ == "__main__":
    main()
