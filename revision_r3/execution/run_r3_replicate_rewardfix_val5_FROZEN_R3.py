from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

import run_r3_rewardfix_val5 as base


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--replicate",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--data-root",
        required=True,
    )

    parser.add_argument(
        "--root-out",
        default="R3_REWARDFIX_VAL5_OUTPUT",
    )

    parser.add_argument(
        "--force",
        action="store_true",
    )

    args = parser.parse_args()

    if not 1 <= args.replicate <= 10:
        raise ValueError(
            "replicate must be in 1..10"
        )

    plan = pd.read_csv(
        "R3_SEED_PLAN.csv"
    )

    row = plan.loc[
        plan["replicate"]
        ==
        args.replicate
    ]

    if len(row) != 1:
        raise RuntimeError(
            "Seed-plan row not found or duplicated."
        )

    row = row.iloc[0]

    tag = (
        f"replicate_{args.replicate:02d}"
    )

    out = (
        Path(args.root_out)
        /
        tag
    )

    report_file = (
        out
        /
        "R3_FAST_SMOKE_REPORT.json"
    )

    summary_file = (
        out
        /
        "summary.csv"
    )

    budget_file = (
        out
        /
        "budget_audit.csv"
    )

    if (
        not args.force
        and report_file.exists()
        and summary_file.exists()
        and budget_file.exists()
    ):
        print(
            f"{tag}: already complete -- SKIP"
        )
        return

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Scenario banks remain fixed across all R3 replicates.
    # --------------------------------------------------------

    base.SEED_TRAIN = int(
        row["scenario_train"]
    )

    base.SEED_VALIDATION = int(
        row["scenario_validation"]
    )

    base.SEED_SEARCH = int(
        row["scenario_search"]
    )

    base.SEED_TEST = int(
        row["scenario_test"]
    )

    # --------------------------------------------------------
    # Algorithmic seeds vary by replicate.
    # --------------------------------------------------------

    base.SEED_ALNS_NOMINAL = int(
        row["alns_nominal"]
    )

    base.SEED_ALNS_MEAN = int(
        row["alns_mean"]
    )

    base.SEED_ALNS_CVAR = int(
        row["alns_cvar"]
    )

    base.SEED_RL_FF = int(
        row["rl_ff_train"]
    )

    base.SEED_RL_GRU = int(
        row["rl_gru_train"]
    )

    base.SEED_RL_SEARCH_FF_MEAN = int(
        row["rl_search_ff_mean"]
    )

    base.SEED_RL_SEARCH_FF_CVAR = int(
        row["rl_search_ff_cvar"]
    )

    base.SEED_RL_SEARCH_GRU_MEAN = int(
        row["rl_search_gru_mean"]
    )

    base.SEED_RL_SEARCH_GRU_CVAR = int(
        row["rl_search_gru_cvar"]
    )

    # Checkpoint validation uses the frozen five-seed
    # CRN tuple defined by run_r3_rewardfix_val5.py.

    seed_manifest = {
        k: int(v)
        for k, v in row.to_dict().items()
        if k != "validation_rollout"
    }

    seed_manifest[
        "validation_rollout_seeds"
    ] = [
        int(v)
        for v in base.VALIDATION_ROLLOUT_SEEDS
    ]

    (
        out
        /
        "seed_manifest.json"
    ).write_text(
        json.dumps(
            seed_manifest,
            indent=2,
        )
    )

    print(
        "======================================"
    )
    print(
        f"R3 MULTISEED REPLICATE "
        f"{args.replicate:02d}"
    )
    print(
        "======================================"
    )

    # base.main() has its own argparse.
    old_argv = sys.argv[:]

    sys.argv = [
        "run_r3_fast_smoke.py",
        "--data-root",
        str(args.data_root),
        "--out",
        str(out),
    ]

    try:
        base.main()

    finally:
        sys.argv = old_argv

    # Add explicit R3 replicate metadata to the report.
    if report_file.exists():

        report = json.loads(
            report_file.read_text()
        )

        report[
            "stage"
        ] = (
            "R3 Day-1 reward-fix VAL5 "
            "multiseed stability analysis"
        )

        report[
            "r3_replicate"
        ] = int(
            args.replicate
        )

        report[
            "r3_design"
        ] = {
            "scenario_banks":
                "fixed across replicates",
            "algorithmic_seeds":
                "varied across replicates",
            "validation_rollout_seeds":
                [
                    int(v)
                    for v in
                    base.VALIDATION_ROLLOUT_SEEDS
                ],
            "validation_selection":
                "mean best objective over 5 fixed CRN rollouts",
            "n_replicates_planned": 10,
        }

        report[
            "algorithmic_seeds"
        ] = seed_manifest

        report_file.write_text(
            json.dumps(
                report,
                indent=2,
            )
        )

    print(
        f"\nR3 replicate "
        f"{args.replicate:02d}: COMPLETE"
    )


if __name__ == "__main__":
    main()
