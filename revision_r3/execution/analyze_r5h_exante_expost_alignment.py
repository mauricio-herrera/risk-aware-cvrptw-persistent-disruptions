from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("R5H_CONFIRMATORY_OUTPUT/runs")

RUN_LEVEL = Path(
    "R5H_CONFIRMATORY_ANALYSIS/"
    "R5H_RUN_LEVEL_180.csv"
)

OUT = Path(
    "R5H_CONFIRMATORY_ANALYSIS"
)

TARGET = 250
CAP = 25000
TOL = 1e-12


def sign_label(x):
    if x > TOL:
        return "positive"
    if x < -TOL:
        return "negative"
    return "zero"


files = sorted(
    ROOT.rglob("path_*.json")
)

if len(files) != 180:
    raise RuntimeError(
        f"Expected 180 checkpoints, found {len(files)}"
    )

attempt_rows = []
integrity_failures = []

for p in files:

    x = json.loads(
        p.read_text()
    )

    for row in x["replan_log"]:

        incumbent = float(
            row["incumbent_search_score"]
        )

        selected = float(
            row["selected_search_score"]
        )

        gain = float(
            row["search_gain"]
        )

        evaluated = int(
            row["evaluated_candidates"]
        )

        decisions = int(
            row["operator_decisions"]
        )

        changed = bool(
            row["route_changed"]
        )

        expected_gain = (
            incumbent - selected
        )

        if abs(
            gain - expected_gain
        ) > TOL:

            integrity_failures.append(
                (
                    x["run_id"],
                    row["attempt_index"],
                    "search_gain_identity",
                    gain,
                    expected_gain,
                )
            )

        if (
            row["prefix_hash_before"]
            !=
            row["prefix_hash_after"]
        ):

            integrity_failures.append(
                (
                    x["run_id"],
                    row["attempt_index"],
                    "prefix_hash_changed",
                )
            )

        suffix_diff = (
            row["incumbent_suffix"]
            !=
            row["selected_suffix"]
        )

        if changed != suffix_diff:

            integrity_failures.append(
                (
                    x["run_id"],
                    row["attempt_index"],
                    "route_changed_suffix_identity",
                    changed,
                    suffix_diff,
                )
            )

        cap_hit = bool(
            evaluated < TARGET
            and
            decisions == CAP
        )

        attempt_rows.append({
            "run_id":
                x["run_id"],

            "day":
                int(x["day"]),

            "replicate":
                int(x["replicate"]),

            "path_index":
                int(x["path_index"]),

            "attempt_index":
                int(row["attempt_index"]),

            "episode_id":
                int(row["episode_id"]),

            "vehicle_id":
                int(row["vehicle_id"]),

            "omi":
                float(row["omi"]),

            "remaining_customers":
                int(
                    row["remaining_customers"]
                ),

            "route_changed":
                changed,

            "search_gain":
                gain,

            "incumbent_search_score":
                incumbent,

            "selected_search_score":
                selected,

            "evaluated_candidates":
                evaluated,

            "operator_decisions":
                decisions,

            "null_proposals":
                int(
                    row["null_proposals"]
                ),

            "scenario_evals":
                int(
                    row["scenario_evals"]
                ),

            "recourse_runtime_s":
                float(
                    row["recourse_runtime_s"]
                ),

            "decision_cap_hit":
                cap_hit,

            "next_node_changed":
                bool(
                    int(row["next_node_before"])
                    !=
                    int(row["next_node_after"])
                ),
        })


if integrity_failures:

    print(
        "INTEGRITY FAILURES:"
    )

    for z in integrity_failures[:20]:
        print(z)

    raise RuntimeError(
        f"{len(integrity_failures)} "
        "replan-log integrity failures."
    )


attempts = pd.DataFrame(
    attempt_rows
)

runs = pd.read_csv(
    RUN_LEVEL
)

# ============================================================
# Attempt-level descriptive diagnostics
# ============================================================

changed_attempts = attempts[
    attempts["route_changed"]
].copy()

changed_attempts[
    "gain_sign"
] = changed_attempts[
    "search_gain"
].map(sign_label)

# ============================================================
# Collapse attempts to run level BEFORE comparing with
# realized outcomes.
#
# search gains from different epochs/banks are not a single
# coherent objective and therefore their sum is only a
# descriptive index. We retain max/mean as well.
# ============================================================

agg = (
    attempts
    .groupby(
        "run_id"
    )
    .agg(
        recourse_attempts=(
            "attempt_index",
            "count",
        ),

        changed_attempts=(
            "route_changed",
            "sum",
        ),

        cap_attempts=(
            "decision_cap_hit",
            "sum",
        ),

        max_search_gain_all=(
            "search_gain",
            "max",
        ),
    )
    .reset_index()
)

chg = (
    changed_attempts
    .groupby(
        "run_id"
    )
    .agg(
        mean_search_gain_changed=(
            "search_gain",
            "mean",
        ),

        max_search_gain_changed=(
            "search_gain",
            "max",
        ),

        sum_search_gain_changed=(
            "search_gain",
            "sum",
        ),

        cap_changed_attempts=(
            "decision_cap_hit",
            "sum",
        ),

        immediate_next_node_changes=(
            "next_node_changed",
            "sum",
        ),
    )
    .reset_index()
)

run_df = (
    runs.merge(
        agg,
        on="run_id",
        how="left",
    )
    .merge(
        chg,
        on="run_id",
        how="left",
    )
)

fill_zero = [
    "recourse_attempts_y",
    "changed_attempts",
    "cap_attempts",
    "max_search_gain_all",
    "mean_search_gain_changed",
    "max_search_gain_changed",
    "sum_search_gain_changed",
    "cap_changed_attempts",
    "immediate_next_node_changes",
]

for col in fill_zero:
    if col in run_df.columns:
        run_df[col] = (
            run_df[col]
            .fillna(0)
        )

run_df[
    "changed_run"
] = (
    run_df["changed_attempts"] > 0
)

run_df[
    "realized_J_sign"
] = run_df[
    "delta_J"
].map(sign_label)

run_df[
    "realized_T_sign"
] = run_df[
    "delta_tardiness"
].map(sign_label)

run_df[
    "realized_D_sign"
] = run_df[
    "delta_distance"
].map(sign_label)


changed_runs = run_df[
    run_df["changed_run"]
].copy()

if len(changed_runs) != 65:
    raise RuntimeError(
        f"Expected 65 changed runs, "
        f"found {len(changed_runs)}"
    )


# ============================================================
# Day-level alignment
# ============================================================

day_rows = []

for day in sorted(
    changed_runs["day"].unique()
):

    d = changed_runs[
        changed_runs["day"] == day
    ]

    pearson = (
        float(
            d[
                [
                    "max_search_gain_changed",
                    "delta_J",
                ]
            ].corr(
                method="pearson"
            ).iloc[0, 1]
        )
        if len(d) > 2
        else np.nan
    )

    spearman = (
        float(
            d[
                [
                    "max_search_gain_changed",
                    "delta_J",
                ]
            ].corr(
                method="spearman"
            ).iloc[0, 1]
        )
        if len(d) > 2
        else np.nan
    )

    day_rows.append({
        "day":
            int(day),

        "changed_runs":
            int(len(d)),

        "realized_J_positive":
            int(
                np.sum(
                    d["delta_J"] > TOL
                )
            ),

        "realized_J_zero":
            int(
                np.sum(
                    np.abs(
                        d["delta_J"]
                    ) <= TOL
                )
            ),

        "realized_J_negative":
            int(
                np.sum(
                    d["delta_J"] < -TOL
                )
            ),

        "mean_max_conditional_gain":
            float(
                d[
                    "max_search_gain_changed"
                ].mean()
            ),

        "median_max_conditional_gain":
            float(
                d[
                    "max_search_gain_changed"
                ].median()
            ),

        "mean_realized_delta_J":
            float(
                d["delta_J"].mean()
            ),

        "median_realized_delta_J":
            float(
                d["delta_J"].median()
            ),

        "pearson_max_gain_vs_delta_J":
            pearson,

        "spearman_max_gain_vs_delta_J":
            spearman,

        "runs_with_cap_during_change":
            int(
                np.sum(
                    d[
                        "cap_changed_attempts"
                    ]
                    > 0
                )
            ),
    })


day_alignment = pd.DataFrame(
    day_rows
)


# ============================================================
# Path-level aggregation: proper 60 Monte Carlo units.
# This is descriptive; no new hypothesis test is introduced.
# ============================================================

path_alignment = (
    run_df
    .groupby(
        [
            "day",
            "path_index",
            "realized_seed",
        ],
        as_index=False,
    )
    .agg(
        mean_delta_J=(
            "delta_J",
            "mean",
        ),

        mean_delta_tardiness=(
            "delta_tardiness",
            "mean",
        ),

        mean_delta_distance=(
            "delta_distance",
            "mean",
        ),

        changed_replicates=(
            "changed_run",
            "sum",
        ),

        mean_max_conditional_gain=(
            "max_search_gain_changed",
            "mean",
        ),

        maximum_conditional_gain=(
            "max_search_gain_changed",
            "max",
        ),
    )
)

if len(path_alignment) != 60:
    raise RuntimeError(
        "Expected exactly 60 path-level units."
    )


# ============================================================
# Console output
# ============================================================

print("=" * 108)
print(
    "R5-H EX ANTE CONDITIONAL GAIN vs "
    "EX POST REALIZED OUTCOME"
)
print("=" * 108)

print()
print("INTEGRITY")
print(
    "search-gain identities       : PASS"
)
print(
    "prefix hashes immutable      : PASS"
)
print(
    "route-change/suffix identity : PASS"
)

print()
print("ATTEMPT LEVEL")
print(
    "all recourse attempts        :",
    len(attempts),
)
print(
    "route-changing attempts      :",
    len(changed_attempts),
)

print(
    "changed gain > 0             :",
    int(
        np.sum(
            changed_attempts[
                "search_gain"
            ] > TOL
        )
    ),
)

print(
    "changed gain = 0             :",
    int(
        np.sum(
            np.abs(
                changed_attempts[
                    "search_gain"
                ]
            ) <= TOL
        )
    ),
)

print(
    "changed gain < 0             :",
    int(
        np.sum(
            changed_attempts[
                "search_gain"
            ] < -TOL
        )
    ),
)

print(
    "changed attempts hitting cap :",
    int(
        changed_attempts[
            "decision_cap_hit"
        ].sum()
    ),
)

print(
    "cap + change with <=1 candidate:",
    int(
        np.sum(
            (
                changed_attempts[
                    "decision_cap_hit"
                ]
            )
            &
            (
                changed_attempts[
                    "evaluated_candidates"
                ] <= 1
            )
        )
    ),
)

print(
    "changed immediate next node  :",
    int(
        changed_attempts[
            "next_node_changed"
        ].sum()
    ),
)

print()
print("RUN LEVEL — FINAL REALIZED OUTCOME")
print(
    "runs with >=1 route change   :",
    len(changed_runs),
)

print(
    changed_runs[
        "realized_J_sign"
    ]
    .value_counts()
    .reindex(
        [
            "positive",
            "zero",
            "negative",
        ],
        fill_value=0,
    )
    .to_string()
)

print()
print(
    "Interpretation: positive delta_J favors DDDAS."
)

print()
print("DAY-LEVEL ALIGNMENT")
print(
    day_alignment.to_string(
        index=False
    )
)

print()
print("PATH-LEVEL ALIGNMENT — TOP 10 BY REALIZED delta_J")

print(
    path_alignment[
        [
            "day",
            "path_index",
            "changed_replicates",
            "mean_max_conditional_gain",
            "mean_delta_J",
            "mean_delta_tardiness",
            "mean_delta_distance",
        ]
    ]
    .sort_values(
        "mean_delta_J",
        ascending=False,
    )
    .head(10)
    .to_string(
        index=False
    )
)

print()
print("PATH-LEVEL ALIGNMENT — BOTTOM 10 BY REALIZED delta_J")

print(
    path_alignment[
        [
            "day",
            "path_index",
            "changed_replicates",
            "mean_max_conditional_gain",
            "mean_delta_J",
            "mean_delta_tardiness",
            "mean_delta_distance",
        ]
    ]
    .sort_values(
        "mean_delta_J",
        ascending=True,
    )
    .head(10)
    .to_string(
        index=False
    )
)

print()
print("=" * 108)
print(
    "DESCRIPTIVE MECHANISTIC ANALYSIS ONLY"
)
print(
    "Conditional search gains are local, bank-specific "
    "decision-time quantities and are not additive global gains."
)
print(
    "No causal interpretation and no new confirmatory "
    "hypothesis test is made."
)
print("=" * 108)


attempts.to_csv(
    OUT /
    "R5H_EXANTE_EXPOST_ATTEMPTS.csv",
    index=False,
)

run_df.to_csv(
    OUT /
    "R5H_EXANTE_EXPOST_RUNS.csv",
    index=False,
)

path_alignment.to_csv(
    OUT /
    "R5H_EXANTE_EXPOST_PATHS.csv",
    index=False,
)

day_alignment.to_csv(
    OUT /
    "R5H_EXANTE_EXPOST_DAY_ALIGNMENT.csv",
    index=False,
)
