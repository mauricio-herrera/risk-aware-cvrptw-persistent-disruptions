from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import run_r3_rewardfix_val5_FROZEN_R3 as base


# ============================================================
# Uniform no-learning policy
# ============================================================

class UniformPolicy(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, *args, **kwargs):
        return torch.zeros(
            (1, 3),
            dtype=torch.float32,
        )


def uniform_policy_step(
    policy,
    policy_type,
    state,
    hidden,
):
    """
    State-independent uniform operator policy.

    Operator sampling deliberately uses PyTorch RNG,
    matching the RNG channel used by the learned policies.
    NumPy RNG therefore remains reserved for q,
    destroy/repair, and SA exactly as in the frozen
    R3 search engine.
    """

    logits = torch.zeros(
        3,
        dtype=torch.float32,
    )

    dist = (
        torch.distributions
        .Categorical(
            logits=logits
        )
    )

    action_tensor = dist.sample()

    return (
        int(action_tensor.item()),
        dist.log_prob(
            action_tensor
        ).squeeze(),
        dist.entropy().squeeze(),
        None,
    )


def no_training_policy(
    policy_type,
    risk_mode,
    d,
    initial,
    train_bank,
    validation_bank,
    coupling,
    seed,
):
    """
    Construct a uniform policy without training or
    checkpoint selection.

    Returns the same interface as train_policy()
    so that the frozen main/search/evaluation machinery
    can be reused unchanged.
    """

    start = time.perf_counter()

    policy = UniformPolicy()
    policy.eval()

    initial_det = base.deterministic_stats(
        initial,
        d,
        base.K,
        base.CAPACITY_SLACK,
    )

    initial_distance = float(
        initial_det["distance_km"]
    )

    tw_scale = max(
        float(
            (
                d.orders.lat_min
                -
                d.orders.eat_min
            ).mean()
        ),
        1.0,
    )

    log = pd.DataFrame(
        columns=[
            "episode",
            "loss",
            "policy_loss",
            "entropy_mean",
            "episode_reward_sum",
            "episode_nulls",
            "validation_score",
            "validation_score_std",
            "validation_rollouts",
            "best_validation_score",
            "validation_nulls",
            "cumulative_train_scenario_evals",
            "cumulative_validation_scenario_evals",
        ]
    )

    return {
        "policy":
            policy,

        # No model selection exists for this control.
        # NaN is used only as explicit non-applicability
        # metadata; it does not enter search or test scoring.
        "best_validation_score":
            float("nan"),

        "train_scenario_evals":
            0,

        "validation_scenario_evals":
            0,

        "training_null_decisions":
            0,

        "runtime_s":
            time.perf_counter() - start,

        "log":
            log,

        "initial_distance":
            initial_distance,

        "tw_scale":
            tw_scale,
    }


# ============================================================
# Output relabeling
# ============================================================

LABEL_MAP = {
    "RL-FF-Mean":
        "Uniform-Mean-FFseed",

    "RL-FF-CVaR":
        "Uniform-CVaR-FFseed",

    "RL-GRU-Mean":
        "Uniform-Mean-GRUseed",

    "RL-GRU-CVaR":
        "Uniform-CVaR-GRUseed",
}


def relabel_outputs(out: Path):

    # Rewrite method names inside text-based outputs.
    for p in sorted(out.rglob("*")):

        if not p.is_file():
            continue

        if p.suffix.lower() in {
            ".csv",
            ".json",
            ".txt",
        }:

            text = p.read_text()

            for old, new in LABEL_MAP.items():
                text = text.replace(
                    old,
                    new,
                )

            p.write_text(text)

    # Rename files containing method labels.
    files = sorted(
        [
            p
            for p in out.rglob("*")
            if p.is_file()
        ],
        key=lambda x: len(str(x)),
        reverse=True,
    )

    for p in files:

        name = p.name

        for old, new in LABEL_MAP.items():
            name = name.replace(
                old,
                new,
            )

        if name != p.name:
            p.rename(
                p.with_name(name)
            )


# ============================================================
# Main replicate wrapper
# ============================================================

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
        default="R3_UNIFORM_CONTROL_OUTPUT",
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
            "Seed-plan row missing or duplicated."
        )

    row = row.iloc[0]

    out = (
        Path(args.root_out)
        /
        f"replicate_{args.replicate:02d}"
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Same ScenarioBanks as final R3-C.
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
    # Same algorithmic/search seeds as paired R3-C methods.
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

    # --------------------------------------------------------
    # Monkeypatch ONLY policy generation/operator selection.
    #
    # Frozen run_policy_search(), neighborhood, objective,
    # q sampling, SA, scenario banks, risk evaluation,
    # budgets, and final testing remain untouched.
    # --------------------------------------------------------

    base.policy_step = (
        uniform_policy_step
    )

    base.train_policy = (
        no_training_policy
    )

    print(
        "======================================"
    )
    print(
        "R3 UNIFORM-POLICY CONTROL"
    )
    print(
        f"replicate={args.replicate:02d}"
    )
    print(
        "P(operator) = (1/3, 1/3, 1/3)"
    )
    print(
        "training = NONE"
    )
    print(
        "======================================"
    )

    print(
        "\nNOTE: during the frozen base run, "
        "console labels RL-* are temporary placeholders."
    )
    print(
        "Outputs are relabeled as Uniform-* "
        "after completion.\n"
    )

    old_argv = sys.argv[:]

    sys.argv = [
        "run_r3_rewardfix_val5_FROZEN_R3.py",
        "--data-root",
        str(args.data_root),
        "--out",
        str(out),
    ]

    try:
        base.main()

    finally:
        sys.argv = old_argv

    relabel_outputs(out)

    metadata = {
        "stage":
            "R3 Day-1 Uniform-Policy control",

        "replicate":
            int(args.replicate),

        "operator_probabilities":
            [
                1.0 / 3.0,
                1.0 / 3.0,
                1.0 / 3.0,
            ],

        "state_dependent":
            False,

        "training":
            False,

        "checkpoint_selection":
            False,

        "search_engine":
            (
                "frozen run_policy_search from "
                "run_r3_rewardfix_val5_FROZEN_R3.py"
            ),

        "search_evaluated_candidates":
            int(
                base.SEARCH_EVALUATED_CANDIDATES
            ),

        "expected_search_scenario_evals":
            int(
                (
                    1
                    +
                    base.SEARCH_EVALUATED_CANDIDATES
                )
                *
                base.N_SEARCH
            ),

        "paired_controls": {
            "Uniform-Mean-FFseed":
                "RL-FF-Mean",

            "Uniform-CVaR-FFseed":
                "RL-FF-CVaR",

            "Uniform-Mean-GRUseed":
                "RL-GRU-Mean",

            "Uniform-CVaR-GRUseed":
                "RL-GRU-CVaR",
        },

        "search_seeds": {
            "Uniform-Mean-FFseed":
                int(
                    row[
                        "rl_search_ff_mean"
                    ]
                ),

            "Uniform-CVaR-FFseed":
                int(
                    row[
                        "rl_search_ff_cvar"
                    ]
                ),

            "Uniform-Mean-GRUseed":
                int(
                    row[
                        "rl_search_gru_mean"
                    ]
                ),

            "Uniform-CVaR-GRUseed":
                int(
                    row[
                        "rl_search_gru_cvar"
                    ]
                ),
        },

        "scenario_bank_seeds": {
            "train":
                int(row["scenario_train"]),

            "validation":
                int(row["scenario_validation"]),

            "search":
                int(row["scenario_search"]),

            "test":
                int(row["scenario_test"]),
        },
    }

    (
        out
        /
        "UNIFORM_CONTROL_METADATA.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
        )
    )

    print()
    print(
        "R3 UNIFORM CONTROL COMPLETE:"
    )
    print(out)


if __name__ == "__main__":
    main()
