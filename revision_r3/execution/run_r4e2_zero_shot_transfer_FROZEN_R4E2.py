from __future__ import annotations

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_r3_rewardfix_val5_FROZEN_R3 as base

from revision_pipeline.config import (
    HawkesConfig,
    CouplingConfig,
    ScenarioConfig,
    ObjectiveConfig,
)

from revision_pipeline.data import load_day_data
from revision_pipeline.scenarios import generate_bank


SOURCE_ROOT = Path(
    "R3_REWARDFIX_VAL5_OUTPUT"
)

INITIAL_ROOT = Path(
    "R4E_CROSSDAY_INITIAL_SOLUTIONS"
)

TARGET_DAYS = tuple(
    range(2, 10)
)

SOURCE_REPS = tuple(
    range(1, 11)
)

MU = 0.01
BETA = 0.60
ETA = 0.35
KAPPA = 0.90

N_SEARCH = 100
N_TEST = 1000

EXPECTED_CANDIDATES = (
    base.SEARCH_EVALUATED_CANDIDATES
)

EXPECTED_EVALS = (
    1 + EXPECTED_CANDIDATES
) * N_SEARCH


def cp(routes):
    return [
        [int(x) for x in r]
        for r in routes
    ]


def seeds(day, source_rep):

    root = (
        20_000_000
        +
        int(day) * 100_000
        +
        int(source_rep) * 100
    )

    return {
        "search_bank": root + 1,
        "test_bank": root + 2,
        "search_mean": root + 11,
        "search_cvar": root + 12,
    }


def load_policy(
    source_rep,
    architecture,
    risk_mode,
):

    if architecture == "ff":
        policy = base.FFPolicy()
        arch_name = "FF"
    else:
        policy = base.GRUPolicy()
        arch_name = "GRU"

    risk_name = (
        "Mean"
        if risk_mode == "mean"
        else "CVaR"
    )

    model_name = (
        f"RL-{arch_name}-{risk_name}.pt"
    )

    path = (
        SOURCE_ROOT
        /
        f"replicate_{source_rep:02d}"
        /
        "models"
        /
        model_name
    )

    if not path.exists():
        raise FileNotFoundError(path)

    state = torch.load(
        path,
        map_location="cpu",
    )

    policy.load_state_dict(
        state,
        strict=True,
    )

    policy.eval()

    return policy, path


def snapshot(policy):

    return {
        k:
            v.detach()
            .cpu()
            .clone()
        for k, v
        in policy.state_dict().items()
    }


def identical_state(a, b):

    if set(a) != set(b):
        return False

    return all(
        torch.equal(
            a[k],
            b[k],
        )
        for k in a
    )


def uniform_policy_step(
    policy,
    policy_type,
    state,
    hidden,
):
    """
    Exact state-independent Uniform selector:
    same PyTorch RNG channel as learned policy.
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

    action = dist.sample()

    return (
        int(action.item()),
        dist.log_prob(action).squeeze(),
        dist.entropy().squeeze(),
        None,
    )


class UniformDummy(torch.nn.Module):

    def forward(
        self,
        *args,
        **kwargs,
    ):
        return torch.zeros(
            (1, 3),
            dtype=torch.float32,
        )


def run_learned(
    policy,
    architecture,
    risk_mode,
    d,
    initial,
    bank,
    coupling,
    initial_distance,
    tw_scale,
    seed,
):

    before = snapshot(
        policy
    )

    result = base.run_policy_search(
        policy,
        architecture,
        risk_mode,
        d,
        initial,
        bank,
        coupling,
        initial_distance,
        tw_scale,
        seed,
    )

    after = snapshot(
        policy
    )

    unchanged = identical_state(
        before,
        after,
    )

    if not unchanged:
        raise RuntimeError(
            "POLICY WEIGHTS CHANGED DURING "
            "ZERO-SHOT SEARCH."
        )

    return result, unchanged


def run_uniform(
    risk_mode,
    d,
    initial,
    bank,
    coupling,
    initial_distance,
    tw_scale,
    seed,
):

    original_step = (
        base.policy_step
    )

    try:

        base.policy_step = (
            uniform_policy_step
        )

        policy = UniformDummy()
        policy.eval()

        return base.run_policy_search(
            policy,
            "ff",
            risk_mode,
            d,
            initial,
            bank,
            coupling,
            initial_distance,
            tw_scale,
            seed,
        )

    finally:

        base.policy_step = (
            original_step
        )


def budget_gate(result, name):

    evals = int(
        result[
            "scenario_evals"
        ]
    )

    candidates = int(
        result[
            "evaluated_candidates"
        ]
    )

    if (
        evals != EXPECTED_EVALS
        or
        candidates
        !=
        EXPECTED_CANDIDATES
    ):
        raise RuntimeError(
            f"Budget failure {name}: "
            f"evals={evals}, "
            f"candidates={candidates}"
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        required=True,
    )

    parser.add_argument(
        "--target-day",
        required=True,
        type=int,
    )

    parser.add_argument(
        "--source-replicate",
        required=True,
        type=int,
    )

    parser.add_argument(
        "--out-root",
        default=(
            "R4E2_ZERO_SHOT_TRANSFER_OUTPUT"
        ),
    )

    args = parser.parse_args()

    day = int(
        args.target_day
    )

    source_rep = int(
        args.source_replicate
    )

    if day not in TARGET_DAYS:
        raise ValueError(
            "target day must be 2,...,9"
        )

    if source_rep not in SOURCE_REPS:
        raise ValueError(
            "source replicate must be 1,...,10"
        )

    out = (
        Path(args.out_root)
        /
        f"day_{day:02d}"
        /
        f"source_{source_rep:02d}"
    )

    routes_dir = (
        out / "routes"
    )

    logs_dir = (
        out / "logs"
    )

    routes_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    logs_dir.mkdir(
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
            "Frozen target initial route "
            "is infeasible."
        )

    initial_det = (
        base.deterministic_stats(
            initial,
            d,
            base.K,
            base.CAPACITY_SLACK,
        )
    )

    initial_distance = float(
        initial_det[
            "distance_km"
        ]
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

    coupling = CouplingConfig(
        kappa=KAPPA,
    )

    scenario_cfg = ScenarioConfig(
        method="pert",
        pert_lambda=4.0,
    )

    seed = seeds(
        day,
        source_rep,
    )

    search_bank = generate_bank(
        d,
        hawkes,
        scenario_cfg,
        N_SEARCH,
        seed[
            "search_bank"
        ],
    )

    test_bank = generate_bank(
        d,
        hawkes,
        scenario_cfg,
        N_TEST,
        seed[
            "test_bank"
        ],
    )

    print(
        "=" * 78
    )

    print(
        "R4-E2 ZERO-SHOT RL TRANSFER"
    )

    print(
        f"TARGET DAY {day} — "
        f"SOURCE CHECKPOINT {source_rep:02d}"
    )

    print(
        "=" * 78
    )

    print(
        "target training       : NONE"
    )

    print(
        "target validation     : NONE"
    )

    print(
        "target weight updates : NONE"
    )

    print(
        f"initial distance      : "
        f"{initial_distance:.6f}"
    )

    print(
        f"TW scale              : "
        f"{tw_scale:.6f}"
    )

    print(
        f"search bank seed      : "
        f"{seed['search_bank']}"
    )

    print(
        f"test bank seed        : "
        f"{seed['test_bank']}"
    )

    results = {}
    model_paths = {}
    weight_gates = {}

    # ========================================================
    # MEAN
    # ========================================================

    for arch in (
        "ff",
        "gru",
    ):

        policy, path = load_policy(
            source_rep,
            arch,
            "mean",
        )

        name = (
            "RL-FF-Mean"
            if arch == "ff"
            else
            "RL-GRU-Mean"
        )

        print(
            f"Running {name}..."
        )

        z, unchanged = run_learned(
            policy,
            arch,
            "mean",
            d,
            initial,
            search_bank,
            coupling,
            initial_distance,
            tw_scale,
            seed[
                "search_mean"
            ],
        )

        budget_gate(
            z,
            name,
        )

        results[name] = z
        model_paths[name] = str(path)
        weight_gates[name] = bool(
            unchanged
        )

    print(
        "Running Uniform-Mean..."
    )

    results[
        "Uniform-Mean"
    ] = run_uniform(
        "mean",
        d,
        initial,
        search_bank,
        coupling,
        initial_distance,
        tw_scale,
        seed[
            "search_mean"
        ],
    )

    budget_gate(
        results[
            "Uniform-Mean"
        ],
        "Uniform-Mean",
    )

    # ========================================================
    # CVaR
    # ========================================================

    for arch in (
        "ff",
        "gru",
    ):

        policy, path = load_policy(
            source_rep,
            arch,
            "cvar",
        )

        name = (
            "RL-FF-CVaR"
            if arch == "ff"
            else
            "RL-GRU-CVaR"
        )

        print(
            f"Running {name}..."
        )

        z, unchanged = run_learned(
            policy,
            arch,
            "cvar",
            d,
            initial,
            search_bank,
            coupling,
            initial_distance,
            tw_scale,
            seed[
                "search_cvar"
            ],
        )

        budget_gate(
            z,
            name,
        )

        results[name] = z
        model_paths[name] = str(path)
        weight_gates[name] = bool(
            unchanged
        )

    print(
        "Running Uniform-CVaR..."
    )

    results[
        "Uniform-CVaR"
    ] = run_uniform(
        "cvar",
        d,
        initial,
        search_bank,
        coupling,
        initial_distance,
        tw_scale,
        seed[
            "search_cvar"
        ],
    )

    budget_gate(
        results[
            "Uniform-CVaR"
        ],
        "Uniform-CVaR",
    )

    print(
        "Search-budget gates   : PASS"
    )

    print(
        "Weight-immutability   : PASS"
    )

    # ========================================================
    # Independent common test
    # ========================================================

    rows = []

    per_scenario = {
        "scenario_id":
            np.arange(
                N_TEST,
                dtype=int,
            )
    }

    for name, z in (
        results.items()
    ):

        routes = cp(
            z["routes"]
        )

        if not base.feasible(
            routes,
            d,
            base.K,
            base.CAPACITY_SLACK,
        ):
            raise RuntimeError(
                f"Infeasible final route: {name}"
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

        risk_mode = (
            "cvar"
            if "CVaR" in name
            else "mean"
        )

        aligned_obj = ObjectiveConfig(
            risk_mode=risk_mode,
            alpha=base.ALPHA,
        )

        J_aligned = base.score(
            det,
            risk,
            aligned_obj,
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

        rows.append({
            "target_day":
                day,

            "source_replicate":
                source_rep,

            "method":
                name,

            "risk_mode":
                risk_mode,

            "initial_distance_km":
                initial_distance,

            "tw_scale":
                tw_scale,

            "distance_km":
                float(
                    det["distance_km"]
                ),

            "tard_mean":
                float(
                    risk["tard_mean"]
                ),

            "tard_std":
                float(
                    risk["tard_std"]
                ),

            "tard_cvar95":
                float(
                    risk["tard_cvar"]
                ),

            "on_time_mean":
                float(
                    risk["on_time_mean"]
                ),

            "omi_exposure_mean":
                float(
                    risk[
                        "omi_exposure_mean"
                    ]
                ),

            "J_aligned":
                float(
                    J_aligned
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
                int(
                    z[
                        "scenario_evals"
                    ]
                ),

            "search_evaluated_candidates":
                int(
                    z[
                        "evaluated_candidates"
                    ]
                ),

            "search_operator_decisions":
                int(
                    z[
                        "operator_decisions"
                    ]
                ),

            "search_null_proposals":
                int(
                    z[
                        "null_proposals"
                    ]
                ),

            "search_runtime_s":
                float(
                    z["runtime_s"]
                ),

            "source_model":
                model_paths.get(
                    name,
                    "NONE",
                ),

            "weights_unchanged":
                weight_gates.get(
                    name,
                    True,
                ),
        })

        per_scenario[name] = (
            risk[
                "per_scenario_tardiness"
            ].copy()
        )

        base.save_routes(
            routes_dir
            /
            f"{name}.json",
            routes,
        )

        z["log"].to_csv(
            logs_dir
            /
            f"{name}_search.csv",
            index=False,
        )

    summary = pd.DataFrame(
        rows
    )

    summary.to_csv(
        out / "summary.csv",
        index=False,
    )

    pd.DataFrame(
        per_scenario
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
        "target_day":
            day,

        "source_replicate":
            source_rep,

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
    }

    pd.DataFrame(
        [contrasts]
    ).to_csv(
        out / "contrasts.csv",
        index=False,
    )

    report = {
        "stage":
            "R4-E2 zero-shot RL transfer",

        "target_day":
            day,

        "source_replicate":
            source_rep,

        "source_training_day":
            1,

        "target_training":
            False,

        "target_validation":
            False,

        "target_checkpoint_selection":
            False,

        "target_gradient_updates":
            False,

        "all_learned_weights_unchanged":
            bool(
                all(
                    weight_gates.values()
                )
            ),

        "search_budget_pass":
            True,

        "seeds":
            seed,

        "model_paths":
            model_paths,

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
                "J_aligned",
            ]
        ].to_string(
            index=False
        )
    )

    print()

    for key, value in contrasts.items():

        if key in (
            "target_day",
            "source_replicate",
        ):
            continue

        print(
            f"{key:32s}: "
            f"{value:+.6f}"
        )

    print()

    print(
        "=" * 78
    )

    print(
        f"R4-E2 DAY {day} "
        f"SOURCE {source_rep:02d}: PASS"
    )

    print(
        "=" * 78
    )


if __name__ == "__main__":
    main()
