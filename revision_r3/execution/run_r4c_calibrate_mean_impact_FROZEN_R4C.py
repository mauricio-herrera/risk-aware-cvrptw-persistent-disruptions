from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from revision_pipeline.data import load_day_data
from revision_pipeline.stochastic import simulate_hawkes_ogata

from r4_matched_memory_FROZEN_R4A import (
    event_config,
)

from run_r4b_environment_diagnostic_FROZEN_R4B import (
    exact_exposure_path,
)


DAY = 1

ETAS = (
    0.00,
    0.15,
    0.35,
    0.55,
    0.70,
)

NOMINAL_ETA = 0.35
NOMINAL_KAPPA = 0.90

# Independent validation of the calibration.
N_VALIDATE = 10_000
VALIDATION_MASTER_SEED = 70001

# Existing CouplingConfig bound.
CLIP_MAX = 3.0


def row_for_eta(df, eta):
    mask = np.isclose(
        df["eta"].to_numpy(float),
        float(eta),
        rtol=0.0,
        atol=1e-12,
    )

    if int(mask.sum()) != 1:
        raise RuntimeError(
            f"Expected exactly one R4-B row for eta={eta}; "
            f"found {int(mask.sum())}."
        )

    return df.loc[mask].iloc[0]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        required=True,
    )

    parser.add_argument(
        "--r4b-summary",
        default=(
            "R4B_ENVIRONMENT_DIAGNOSTIC_OUTPUT/"
            "R4B_ENVIRONMENT_SUMMARY.csv"
        ),
    )

    parser.add_argument(
        "--out",
        default=(
            "R4C_MEAN_IMPACT_CALIBRATION_OUTPUT"
        ),
    )

    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_file = Path(
        args.r4b_summary
    )

    if not summary_file.exists():
        raise FileNotFoundError(
            summary_file
        )

    env = pd.read_csv(
        summary_file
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

    print(
        "=============================================="
    )
    print(
        "R4-C MEAN-IMPACT MATCHING CALIBRATION"
    )
    print(
        "=============================================="
    )

    print(
        f"Day                    : {DAY}"
    )
    print(
        f"Horizon                : {horizon:.6f} min"
    )
    print(
        f"Reference eta          : {NOMINAL_ETA}"
    )
    print(
        f"Reference kappa        : {NOMINAL_KAPPA}"
    )
    print(
        f"Fresh validation paths: {N_VALIDATE}"
    )
    print()

    # ========================================================
    # Calibration from frozen R4-B
    # ========================================================

    nominal_row = row_for_eta(
        env,
        NOMINAL_ETA,
    )

    nominal_mean_omi = float(
        nominal_row[
            "time_mean_omi"
        ]
    )

    target_excess_multiplier = (
        NOMINAL_KAPPA
        *
        nominal_mean_omi
    )

    target_mean_multiplier = (
        1.0
        +
        target_excess_multiplier
    )

    print(
        "[G1] KAPPA CALIBRATION"
    )

    print(
        f"R4-B nominal mean OMI      = "
        f"{nominal_mean_omi:.12f}"
    )

    print(
        f"Target mean multiplier     = "
        f"{target_mean_multiplier:.12f}"
    )

    calibration_rows = []
    kappa_map = {}

    g1 = True

    for eta in ETAS:

        row = row_for_eta(
            env,
            eta,
        )

        mean_omi = float(
            row[
                "time_mean_omi"
            ]
        )

        if mean_omi <= 0.0:
            raise RuntimeError(
                f"Non-positive mean OMI at eta={eta}."
            )

        if np.isclose(
            eta,
            NOMINAL_ETA,
            atol=1e-12,
            rtol=0.0,
        ):
            # Preserve the nominal model EXACTLY.
            kappa = NOMINAL_KAPPA
        else:
            kappa = (
                target_excess_multiplier
                /
                mean_omi
            )

        implied = (
            1.0
            +
            kappa
            *
            mean_omi
        )

        # Since OMI < 1, an upper clipping event is impossible
        # whenever 1 + kappa <= CLIP_MAX.
        no_clip_bound = (
            1.0 + kappa
            <=
            CLIP_MAX
        )

        match = np.isclose(
            implied,
            target_mean_multiplier,
            atol=1e-12,
            rtol=0.0,
        )

        ok = bool(
            no_clip_bound
            and
            match
            and
            kappa > 0.0
        )

        g1 &= ok

        kappa_map[
            float(eta)
        ] = float(kappa)

        calibration_rows.append({
            "eta":
                eta,

            "r4b_time_mean_omi":
                mean_omi,

            "kappa":
                kappa,

            "implied_mean_multiplier":
                implied,

            "target_mean_multiplier":
                target_mean_multiplier,

            "max_multiplier_bound":
                1.0 + kappa,

            "no_upper_clipping":
                no_clip_bound,

            "calibration_pass":
                ok,
        })

        print(
            f"eta={eta:4.2f} "
            f"OMI={mean_omi:.10f} "
            f"kappa={kappa:.10f} "
            f"E[M]={implied:.10f} "
            f"max_bound={1.0+kappa:.4f} "
            f"{'PASS' if ok else 'FAIL'}"
        )

    print(
        "G1:",
        "PASS" if g1 else "FAIL",
    )

    calibration_df = pd.DataFrame(
        calibration_rows
    )

    calibration_df.to_csv(
        out
        /
        "R4C_KAPPA_CALIBRATION.csv",
        index=False,
    )

    if not g1:
        raise RuntimeError(
            "R4-C kappa calibration failed."
        )

    # ========================================================
    # G2 — exact nominal preservation
    # ========================================================

    nominal_kappa_recovered = (
        kappa_map[
            NOMINAL_ETA
        ]
    )

    g2 = (
        nominal_kappa_recovered
        ==
        NOMINAL_KAPPA
    )

    print()
    print(
        "[G2] NOMINAL KAPPA PRESERVATION"
    )

    print(
        f"kappa(eta=.35) = "
        f"{nominal_kappa_recovered:.17g}"
    )

    print(
        "G2:",
        "PASS" if g2 else "FAIL",
    )

    # ========================================================
    # G3 — fresh independent environmental validation
    # ========================================================

    print()
    print(
        "[G3] FRESH MEAN-MULTIPLIER VALIDATION"
    )

    root = np.random.SeedSequence(
        VALIDATION_MASTER_SEED
    )

    children = root.spawn(
        N_VALIDATE
    )

    seeds = [
        int(
            child.generate_state(
                1,
                dtype=np.uint64,
            )[0]
            %
            (2**63 - 1)
        )
        for child in children
    ]

    omi_by_eta = {}
    multiplier_by_eta = {}

    for eta in ETAS:

        cfg = event_config(
            eta,
            horizon,
        )

        omi_values = np.empty(
            N_VALIDATE,
            dtype=float,
        )

        for sid, seed in enumerate(
            seeds
        ):

            rng = np.random.default_rng(
                seed
            )

            events = simulate_hawkes_ogata(
                cfg,
                rng,
            )

            exposure = exact_exposure_path(
                events,
                horizon,
            )

            omi_values[sid] = float(
                exposure[
                    "time_mean_omi"
                ]
            )

        kappa = kappa_map[
            float(eta)
        ]

        multiplier_values = (
            1.0
            +
            kappa
            *
            omi_values
        )

        omi_by_eta[
            float(eta)
        ] = omi_values

        multiplier_by_eta[
            float(eta)
        ] = multiplier_values

    nominal_multiplier = (
        multiplier_by_eta[
            NOMINAL_ETA
        ]
    )

    validation_rows = []
    g3 = True

    for eta in ETAS:

        values = multiplier_by_eta[
            float(eta)
        ]

        paired_delta = (
            values
            -
            nominal_multiplier
        )

        mean_multiplier = float(
            values.mean()
        )

        delta_mean = float(
            paired_delta.mean()
        )

        se_paired = (
            float(
                paired_delta.std(
                    ddof=1
                )
            )
            /
            math.sqrt(
                N_VALIDATE
            )
        )

        # Statistical tolerance plus a 2% tolerance on the
        # nominal disruption component (not on the full 1+M).
        tolerance = max(
            4.0
            *
            se_paired,

            0.02
            *
            target_excess_multiplier,
        )

        ok = (
            abs(delta_mean)
            <=
            tolerance
        )

        g3 &= ok

        validation_rows.append({
            "eta":
                eta,

            "kappa":
                kappa_map[
                    float(eta)
                ],

            "fresh_time_mean_omi":
                float(
                    omi_by_eta[
                        float(eta)
                    ].mean()
                ),

            "fresh_mean_multiplier":
                mean_multiplier,

            "nominal_fresh_mean_multiplier":
                float(
                    nominal_multiplier.mean()
                ),

            "paired_mean_delta_vs_eta035":
                delta_mean,

            "paired_se":
                se_paired,

            "gate_tolerance":
                tolerance,

            "pass":
                ok,
        })

        print(
            f"eta={eta:4.2f} "
            f"kappa={kappa_map[float(eta)]:.8f} "
            f"E[M]={mean_multiplier:.10f} "
            f"delta_vs_.35={delta_mean:+.3e} "
            f"tol={tolerance:.3e} "
            f"{'PASS' if ok else 'FAIL'}"
        )

    print(
        "G3:",
        "PASS" if g3 else "FAIL",
    )

    validation_df = pd.DataFrame(
        validation_rows
    )

    validation_df.to_csv(
        out
        /
        "R4C_FRESH_VALIDATION.csv",
        index=False,
    )

    # ========================================================
    # Save frozen parameter map
    # ========================================================

    parameter_map = {
        f"{eta:.2f}":
            kappa_map[
                float(eta)
            ]
        for eta in ETAS
    }

    (
        out
        /
        "R4C_KAPPA_MAP.json"
    ).write_text(
        json.dumps(
            parameter_map,
            indent=2,
        )
    )

    overall = bool(
        g1
        and
        g2
        and
        g3
    )

    report = {
        "stage":
            "R4-C mean-impact-matched persistence calibration",

        "day":
            DAY,

        "horizon_min":
            horizon,

        "reference_eta":
            NOMINAL_ETA,

        "reference_kappa":
            NOMINAL_KAPPA,

        "r4b_nominal_time_mean_omi":
            nominal_mean_omi,

        "target_excess_multiplier":
            target_excess_multiplier,

        "target_mean_multiplier":
            target_mean_multiplier,

        "validation_paths":
            N_VALIDATE,

        "validation_master_seed":
            VALIDATION_MASTER_SEED,

        "kappa_map":
            parameter_map,

        "gates": {
            "G1_calibration":
                g1,

            "G2_nominal_preservation":
                g2,

            "G3_fresh_validation":
                g3,
        },

        "overall_pass":
            overall,
    }

    (
        out
        /
        "R4C_MEAN_IMPACT_CALIBRATION_REPORT.json"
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
        "R4-C MEAN-IMPACT CALIBRATION:",
        "PASS" if overall else "FAIL",
    )
    print(
        "=============================================="
    )

    print()
    print(
        calibration_df[
            [
                "eta",
                "r4b_time_mean_omi",
                "kappa",
                "implied_mean_multiplier",
                "max_multiplier_bound",
            ]
        ].to_string(
            index=False
        )
    )

    if not overall:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
