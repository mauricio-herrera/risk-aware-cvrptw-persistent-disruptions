from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent

RUNS = (
    ROOT
    /
    "R5H_CONFIRMATORY_OUTPUT"
    /
    "runs"
)

RUN_MANIFEST = (
    ROOT
    /
    "R5H_CONFIRMATORY_RUNS_SHA256.txt"
)

POSTEXEC_FREEZE = (
    ROOT
    /
    "R5H_POSTEXECUTION_FREEZE_SHA256.txt"
)

OUT = (
    ROOT
    /
    "R5H_CONFIRMATORY_ANALYSIS"
)

EXPECTED_RUNS = 180
EXPECTED_PATH_UNITS = 60
EXPECTED_DAYS = [2, 5, 7]

BOOTSTRAP_REPS = 50000
BOOTSTRAP_SEED = 20260910


def sha256_file(path: Path) -> str:

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def verify_run_manifest():

    failures = []

    for raw in (
        RUN_MANIFEST
        .read_text()
        .splitlines()
    ):

        line = raw.strip()

        if not line:
            continue

        expected, rel = (
            line.split(
                maxsplit=1
            )
        )

        p = ROOT / rel.strip()

        if not p.exists():

            failures.append(
                (
                    str(p),
                    "missing",
                )
            )

            continue

        actual = sha256_file(
            p
        )

        if actual != expected:

            failures.append(
                (
                    str(p),
                    expected,
                    actual,
                )
            )

    if failures:

        raise RuntimeError(
            f"Frozen checkpoint failure: "
            f"{failures[:5]}"
        )


def bootstrap_mean_ci(
    values,
    rng,
    reps=BOOTSTRAP_REPS,
):

    x = np.asarray(
        values,
        dtype=float,
    )

    if x.size == 0:
        return (
            np.nan,
            np.nan,
        )

    idx = rng.integers(
        0,
        x.size,
        size=(
            reps,
            x.size,
        ),
    )

    means = x[
        idx
    ].mean(
        axis=1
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


def main():

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # Frozen-input integrity
    # ========================================================

    verify_run_manifest()

    files = sorted(
        RUNS.rglob(
            "path_*.json"
        )
    )

    if len(files) != EXPECTED_RUNS:

        raise RuntimeError(
            f"Expected {EXPECTED_RUNS} checkpoints, "
            f"found {len(files)}."
        )

    # ========================================================
    # Run-level table: 180 executions
    # ========================================================

    rows = []

    attempt_rows = []

    for p in files:

        x = json.loads(
            p.read_text()
        )

        if x.get(
            "status"
        ) != "completed":

            raise RuntimeError(
                f"Non-completed checkpoint: {p}"
            )

        sm = x[
            "static_metrics"
        ]

        dm = x[
            "dddas_metrics"
        ]

        pc = x[
            "paired_contrasts"
        ]

        op = x[
            "operational"
        ]

        rows.append({
            "run_id":
                x["run_id"],

            "day":
                int(
                    x["day"]
                ),

            "replicate":
                int(
                    x["replicate"]
                ),

            "path_index":
                int(
                    x["path_index"]
                ),

            "realized_seed":
                int(
                    x["realized_seed"]
                ),

            "realized_path_hash":
                x[
                    "realized_path_hash"
                ],

            "static_distance":
                float(
                    sm["distance"]
                ),

            "dddas_distance":
                float(
                    dm["distance"]
                ),

            "static_tardiness":
                float(
                    sm["tardiness"]
                ),

            "dddas_tardiness":
                float(
                    dm["tardiness"]
                ),

            "static_J":
                float(
                    sm["J_realized"]
                ),

            "dddas_J":
                float(
                    dm["J_realized"]
                ),

            "static_on_time":
                float(
                    sm["on_time"]
                ),

            "dddas_on_time":
                float(
                    dm["on_time"]
                ),

            "static_max_tardiness":
                float(
                    sm[
                        "max_tardiness"
                    ]
                ),

            "dddas_max_tardiness":
                float(
                    dm[
                        "max_tardiness"
                    ]
                ),

            "delta_distance":
                float(
                    pc[
                        "delta_distance_static_minus_dddas"
                    ]
                ),

            "delta_tardiness":
                float(
                    pc[
                        "delta_tardiness_static_minus_dddas"
                    ]
                ),

            "delta_J":
                float(
                    pc[
                        "delta_J_static_minus_dddas"
                    ]
                ),

            "delta_max_tardiness":
                float(
                    pc[
                        "delta_max_tardiness_static_minus_dddas"
                    ]
                ),

            "delta_on_time":
                float(
                    pc[
                        "delta_on_time_dddas_minus_static"
                    ]
                ),

            "episodes":
                int(
                    x[
                        "episodes_opened"
                    ]
                ),

            "recourse_attempts":
                int(
                    op[
                        "recourse_attempts"
                    ]
                ),

            "route_changes":
                int(
                    x[
                        "route_changes"
                    ]
                ),

            "evaluated_candidates":
                int(
                    op[
                        "evaluated_candidates_total"
                    ]
                ),

            "operator_decisions":
                int(
                    op[
                        "operator_decisions_total"
                    ]
                ),

            "null_proposals":
                int(
                    op[
                        "null_proposals_total"
                    ]
                ),

            "decision_cap_terminations":
                int(
                    op[
                        "decision_cap_terminations"
                    ]
                ),

            "scenario_evaluations":
                int(
                    op[
                        "scenario_evaluations_total"
                    ]
                ),

            "dddas_wall_seconds":
                float(
                    x[
                        "dddas_wall_seconds"
                    ]
                ),
        })

        ev = op[
            "evaluated_candidates_per_attempt"
        ]

        dec = op[
            "operator_decisions_per_attempt"
        ]

        nul = op[
            "null_proposals_per_attempt"
        ]

        sev = op[
            "scenario_evaluations_per_attempt"
        ]

        rt = op[
            "recourse_runtime_s_per_attempt"
        ]

        cap = op[
            "decision_cap_hit_per_attempt"
        ]

        for j in range(
            len(ev)
        ):

            attempt_rows.append({
                "run_id":
                    x[
                        "run_id"
                    ],

                "day":
                    int(
                        x[
                            "day"
                        ]
                    ),

                "replicate":
                    int(
                        x[
                            "replicate"
                        ]
                    ),

                "path_index":
                    int(
                        x[
                            "path_index"
                        ]
                    ),

                "attempt_index":
                    j + 1,

                "evaluated_candidates":
                    int(
                        ev[j]
                    ),

                "operator_decisions":
                    int(
                        dec[j]
                    ),

                "null_proposals":
                    int(
                        nul[j]
                    ),

                "scenario_evaluations":
                    int(
                        sev[j]
                    ),

                "recourse_runtime_s":
                    float(
                        rt[j]
                    ),

                "decision_cap_hit":
                    bool(
                        cap[j]
                    ),
            })

    run_df = pd.DataFrame(
        rows
    )

    attempt_df = pd.DataFrame(
        attempt_rows
    )

    # ========================================================
    # Basic structural gates
    # ========================================================

    if run_df.shape[0] != 180:
        raise RuntimeError(
            "Run-level row count failed."
        )

    if sorted(
        run_df[
            "day"
        ].unique()
    ) != EXPECTED_DAYS:
        raise RuntimeError(
            "Unexpected day set."
        )

    # Each day/path must have exactly 3 route replicates.
    rep_counts = (
        run_df
        .groupby(
            [
                "day",
                "path_index",
            ]
        )
        .size()
    )

    if not (
        rep_counts == 3
    ).all():
        raise RuntimeError(
            "Expected exactly 3 route replicates "
            "per day/path."
        )

    # Same realized environment across the three replicates.
    hash_counts = (
        run_df
        .groupby(
            [
                "day",
                "path_index",
            ]
        )[
            "realized_path_hash"
        ]
        .nunique()
    )

    if not (
        hash_counts == 1
    ).all():
        raise RuntimeError(
            "CRN hash gate failed."
        )

    # ========================================================
    # Path-level aggregation.
    #
    # This is the key anti-pseudoreplication step:
    # average the 3 preoperational route replicates for each
    # fixed day × realized environment.
    # ========================================================

    metric_cols = [
        "static_distance",
        "dddas_distance",
        "static_tardiness",
        "dddas_tardiness",
        "static_J",
        "dddas_J",
        "static_on_time",
        "dddas_on_time",
        "static_max_tardiness",
        "dddas_max_tardiness",
        "delta_distance",
        "delta_tardiness",
        "delta_J",
        "delta_max_tardiness",
        "delta_on_time",
    ]

    path_df = (
        run_df
        .groupby(
            [
                "day",
                "path_index",
                "realized_seed",
                "realized_path_hash",
            ],
            as_index=False,
        )[
            metric_cols
        ]
        .mean()
    )

    if path_df.shape[0] != EXPECTED_PATH_UNITS:

        raise RuntimeError(
            f"Expected 60 path units; "
            f"found {path_df.shape[0]}."
        )

    # ========================================================
    # Day-level scientific summaries.
    # Bootstrap is over the 20 realized paths conditional
    # on each selected day.
    # ========================================================

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    scientific_metrics = [
        "delta_J",
        "delta_tardiness",
        "delta_distance",
        "delta_max_tardiness",
        "delta_on_time",
    ]

    day_rows = []

    for day in EXPECTED_DAYS:

        dd = path_df[
            path_df[
                "day"
            ]
            ==
            day
        ]

        if len(dd) != 20:

            raise RuntimeError(
                f"Day {day} does not have 20 path units."
            )

        for metric in scientific_metrics:

            v = dd[
                metric
            ].to_numpy(
                dtype=float
            )

            lo, hi = bootstrap_mean_ci(
                v,
                rng,
            )

            day_rows.append({
                "day":
                    day,

                "metric":
                    metric,

                "n_realized_paths":
                    len(v),

                "mean":
                    float(
                        np.mean(v)
                    ),

                "sd":
                    float(
                        np.std(
                            v,
                            ddof=1,
                        )
                    ),

                "median":
                    float(
                        np.median(v)
                    ),

                "q25":
                    float(
                        np.quantile(
                            v,
                            0.25,
                        )
                    ),

                "q75":
                    float(
                        np.quantile(
                            v,
                            0.75,
                        )
                    ),

                "min":
                    float(
                        np.min(v)
                    ),

                "max":
                    float(
                        np.max(v)
                    ),

                "bootstrap95_low":
                    lo,

                "bootstrap95_high":
                    hi,

                "positive_paths":
                    int(
                        np.sum(
                            v > 0
                        )
                    ),

                "zero_paths":
                    int(
                        np.sum(
                            v == 0
                        )
                    ),

                "negative_paths":
                    int(
                        np.sum(
                            v < 0
                        )
                    ),
            })

    day_summary = pd.DataFrame(
        day_rows
    )

    # ========================================================
    # Cross-day descriptive summary.
    #
    # Exactly one contribution per selected day.
    # No n=180 or n=60 population inference.
    # ========================================================

    day_means_wide = (
        day_summary[
            [
                "day",
                "metric",
                "mean",
            ]
        ]
        .pivot(
            index="day",
            columns="metric",
            values="mean",
        )
        .reset_index()
    )

    cross_rows = []

    for metric in scientific_metrics:

        v = (
            day_means_wide[
                metric
            ]
            .to_numpy(
                dtype=float
            )
        )

        cross_rows.append({
            "metric":
                metric,

            "n_days":
                3,

            "mean_of_day_means":
                float(
                    np.mean(v)
                ),

            "median_day_mean":
                float(
                    np.median(v)
                ),

            "minimum_day_mean":
                float(
                    np.min(v)
                ),

            "maximum_day_mean":
                float(
                    np.max(v)
                ),

            "positive_days":
                int(
                    np.sum(
                        v > 0
                    )
                ),

            "zero_days":
                int(
                    np.sum(
                        v == 0
                    )
                ),

            "negative_days":
                int(
                    np.sum(
                        v < 0
                    )
                ),
        })

    cross_day = pd.DataFrame(
        cross_rows
    )

    # ========================================================
    # Operational summaries.
    # These describe online computational behavior.
    # ========================================================

    operational_by_day = (
        run_df
        .groupby(
            "day"
        )
        .agg(
            runs=(
                "run_id",
                "count",
            ),

            episodes=(
                "episodes",
                "sum",
            ),

            recourse_attempts=(
                "recourse_attempts",
                "sum",
            ),

            route_changes=(
                "route_changes",
                "sum",
            ),

            decision_cap_terminations=(
                "decision_cap_terminations",
                "sum",
            ),

            scenario_evaluations=(
                "scenario_evaluations",
                "sum",
            ),

            dddas_wall_seconds=(
                "dddas_wall_seconds",
                "sum",
            ),
        )
        .reset_index()
    )

    operational_by_day[
        "route_change_per_attempt"
    ] = np.where(
        operational_by_day[
            "recourse_attempts"
        ] > 0,
        operational_by_day[
            "route_changes"
        ]
        /
        operational_by_day[
            "recourse_attempts"
        ],
        np.nan,
    )

    operational_by_day[
        "cap_termination_per_attempt"
    ] = np.where(
        operational_by_day[
            "recourse_attempts"
        ] > 0,
        operational_by_day[
            "decision_cap_terminations"
        ]
        /
        operational_by_day[
            "recourse_attempts"
        ],
        np.nan,
    )

    total_attempts = int(
        attempt_df.shape[0]
    )

    total_caps = int(
        attempt_df[
            "decision_cap_hit"
        ].sum()
    )

    operational_total = {
        "runs":
            int(
                len(
                    run_df
                )
            ),

        "unique_realized_environments":
            int(
                len(
                    path_df
                )
            ),

        "recourse_attempts":
            total_attempts,

        "decision_cap_terminations":
            total_caps,

        "decision_cap_fraction":
            float(
                total_caps
                /
                total_attempts
            )
            if total_attempts
            else 0.0,

        "route_changes":
            int(
                run_df[
                    "route_changes"
                ].sum()
            ),

        "route_change_fraction_per_attempt":
            float(
                run_df[
                    "route_changes"
                ].sum()
                /
                total_attempts
            )
            if total_attempts
            else 0.0,

        "conditional_scenario_evaluations":
            int(
                run_df[
                    "scenario_evaluations"
                ].sum()
            ),

        "total_DDDAS_wall_seconds":
            float(
                run_df[
                    "dddas_wall_seconds"
                ].sum()
            ),

        "mean_DDDAS_wall_seconds_per_run":
            float(
                run_df[
                    "dddas_wall_seconds"
                ].mean()
            ),

        "max_DDDAS_wall_seconds_per_run":
            float(
                run_df[
                    "dddas_wall_seconds"
                ].max()
            ),

        "mean_recourse_runtime_seconds":
            float(
                attempt_df[
                    "recourse_runtime_s"
                ].mean()
            )
            if total_attempts
            else 0.0,

        "max_recourse_runtime_seconds":
            float(
                attempt_df[
                    "recourse_runtime_s"
                ].max()
            )
            if total_attempts
            else 0.0,
    }

    # ========================================================
    # Save
    # ========================================================

    run_df.to_csv(
        OUT
        /
        "R5H_RUN_LEVEL_180.csv",
        index=False,
    )

    path_df.to_csv(
        OUT
        /
        "R5H_PATH_LEVEL_60.csv",
        index=False,
    )

    attempt_df.to_csv(
        OUT
        /
        "R5H_RECOURSE_ATTEMPT_LEVEL.csv",
        index=False,
    )

    day_summary.to_csv(
        OUT
        /
        "R5H_DAY_LEVEL_SCIENTIFIC_SUMMARY.csv",
        index=False,
    )

    day_means_wide.to_csv(
        OUT
        /
        "R5H_DAY_MEANS.csv",
        index=False,
    )

    cross_day.to_csv(
        OUT
        /
        "R5H_CROSS_DAY_DESCRIPTIVE.csv",
        index=False,
    )

    operational_by_day.to_csv(
        OUT
        /
        "R5H_OPERATIONAL_BY_DAY.csv",
        index=False,
    )

    report = {
        "stage":
            "R5-H confirmatory statistical analysis",

        "frozen_inputs_verified":
            True,

        "run_level_rows":
            int(
                len(
                    run_df
                )
            ),

        "path_level_units":
            int(
                len(
                    path_df
                )
            ),

        "selected_days":
            EXPECTED_DAYS,

        "route_replicates_per_day_path":
            3,

        "realized_paths_per_day":
            20,

        "bootstrap_reps":
            BOOTSTRAP_REPS,

        "bootstrap_seed":
            BOOTSTRAP_SEED,

        "bootstrap_interpretation":
            (
                "Monte Carlo uncertainty conditional "
                "on each prospectively selected day; "
                "not population-level cross-day inference."
            ),

        "cross_day_inference":
            (
                "descriptive only because the deep "
                "R5-H analysis contains three selected days"
            ),

        "positive_delta_interpretation":
            (
                "positive delta_distance, delta_tardiness, "
                "and delta_J favor DDDAS"
            ),

        "operational_total":
            operational_total,
    }

    (
        OUT
        /
        "R5H_ANALYSIS_REPORT.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
        )
    )

    # ========================================================
    # Console: enough to interpret, but no hidden testing.
    # ========================================================

    print("=" * 104)
    print(
        "R5-H CONFIRMATORY ANALYSIS"
    )
    print("=" * 104)

    print(
        "run-level executions              :",
        len(
            run_df
        ),
    )

    print(
        "day x realized-path units          :",
        len(
            path_df
        ),
    )

    print(
        "selected days                      :",
        EXPECTED_DAYS,
    )

    print()

    print(
        "DAY-LEVEL SCIENTIFIC RESULTS"
    )

    display = day_summary[
        day_summary[
            "metric"
        ].isin(
            [
                "delta_J",
                "delta_tardiness",
                "delta_distance",
            ]
        )
    ][
        [
            "day",
            "metric",
            "mean",
            "median",
            "bootstrap95_low",
            "bootstrap95_high",
            "positive_paths",
            "zero_paths",
            "negative_paths",
        ]
    ]

    print(
        display.to_string(
            index=False
        )
    )

    print()

    print(
        "CROSS-DAY DESCRIPTIVE SUMMARY"
    )

    print(
        cross_day.to_string(
            index=False
        )
    )

    print()

    print(
        "OPERATIONAL BY DAY"
    )

    print(
        operational_by_day.to_string(
            index=False
        )
    )

    print()

    print(
        "TOTAL RECOURSE ATTEMPTS             :",
        total_attempts,
    )

    print(
        "DECISION-CAP TERMINATIONS           :",
        total_caps,
    )

    print(
        "CAP FRACTION                        :",
        f"{operational_total['decision_cap_fraction']:.6f}",
    )

    print(
        "ROUTE CHANGES                       :",
        operational_total[
            "route_changes"
        ],
    )

    print(
        "TOTAL CONDITIONAL SCENARIO EVALS    :",
        operational_total[
            "conditional_scenario_evaluations"
        ],
    )

    print(
        "TOTAL DDDAS WALL HOURS              :",
        f"{operational_total['total_DDDAS_wall_seconds']/3600:.4f}",
    )

    print()
    print(
        "No n=180 population inference was performed."
    )

    print(
        "No realized-CVaR quantity was constructed."
    )

    print("=" * 104)


if __name__ == "__main__":
    main()
