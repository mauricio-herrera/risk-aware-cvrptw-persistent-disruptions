from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent

OUT = ROOT / "R5H_CONFIRMATORY_OUTPUT"
RUNS = OUT / "runs"

PROTOCOL_FILE = ROOT / "R5H_CONFIRMATORY_PROTOCOL.json"
SCHEDULE_FILE = ROOT / "R5H_CONFIRMATORY_SEED_SCHEDULE.csv"

EXECUTION_FREEZE = ROOT / "R5H_EXECUTION_CODE_FREEZE_SHA256.txt"

COMPLETE_FILE = OUT / "R5H_EXECUTION_COMPLETE.json"
CURRENT_RUN_FILE = OUT / "CURRENT_RUN.json"

EXPECTED_RUNS = 180
EXPECTED_UNIQUE_ENVIRONMENTS = 60

N_CONDITIONAL = 100
TARGET_CANDIDATES = 250
MAX_DECISIONS = 25000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def run_id(day, replicate, path_index):
    return (
        f"D{int(day):02d}"
        f"_R{int(replicate):02d}"
        f"_P{int(path_index):03d}"
    )


def verify_manifest(path: Path):

    failures = []
    checked = 0

    for raw in path.read_text().splitlines():

        line = raw.strip()

        if not line:
            continue

        parts = line.split(maxsplit=1)

        if len(parts) != 2:
            failures.append(
                (line, "malformed")
            )
            continue

        expected = parts[0]
        rel = parts[1].strip()

        p = ROOT / rel

        if not p.exists():
            failures.append(
                (rel, "missing")
            )
            continue

        actual = sha256_file(p)

        checked += 1

        if actual != expected:
            failures.append(
                (
                    rel,
                    f"expected={expected} actual={actual}",
                )
            )

    return checked, failures


def main():

    gates = {}

    # ========================================================
    # 1. Execution code remained frozen.
    # ========================================================

    if not EXECUTION_FREEZE.exists():
        raise RuntimeError(
            "Missing execution-code freeze manifest."
        )

    n_manifest, manifest_failures = (
        verify_manifest(
            EXECUTION_FREEZE
        )
    )

    gates[
        "execution_freeze_unchanged"
    ] = (
        len(manifest_failures) == 0
    )

    # ========================================================
    # 2. Frozen protocol / schedule.
    # ========================================================

    protocol_sha = sha256_file(
        PROTOCOL_FILE
    )

    schedule_sha = sha256_file(
        SCHEDULE_FILE
    )

    schedule = pd.read_csv(
        SCHEDULE_FILE
    )

    gates[
        "schedule_180_rows"
    ] = (
        len(schedule)
        ==
        EXPECTED_RUNS
    )

    schedule_by_id = {}

    for ordinal, (_, row) in enumerate(
        schedule.iterrows(),
        start=1,
    ):

        rid = run_id(
            row["day"],
            row["replicate"],
            row["path_index"],
        )

        if rid in schedule_by_id:
            raise RuntimeError(
                f"Duplicate scheduled run_id: {rid}"
            )

        schedule_by_id[rid] = {
            "ordinal":
                ordinal,

            "day":
                int(row["day"]),

            "replicate":
                int(row["replicate"]),

            "path_index":
                int(row["path_index"]),

            "realized_seed":
                int(row["realized_seed"]),

            "recourse_master_seed":
                int(
                    row[
                        "recourse_master_seed"
                    ]
                ),

            "route_file":
                str(row["route_file"]),
        }

    gates[
        "schedule_unique_run_ids"
    ] = (
        len(schedule_by_id)
        ==
        EXPECTED_RUNS
    )

    # ========================================================
    # 3. Completion marker.
    # ========================================================

    gates[
        "completion_marker_exists"
    ] = COMPLETE_FILE.exists()

    if COMPLETE_FILE.exists():

        completion = json.loads(
            COMPLETE_FILE.read_text()
        )

        gates[
            "completion_status_complete"
        ] = (
            completion.get("status")
            ==
            "COMPLETE"
        )

        gates[
            "completion_180_runs"
        ] = (
            int(
                completion.get(
                    "completed_runs",
                    -1,
                )
            )
            ==
            EXPECTED_RUNS
        )

        gates[
            "completion_performance_not_aggregated"
        ] = (
            completion.get(
                "performance_aggregation_performed"
            )
            is False
        )

        gates[
            "completion_protocol_sha"
        ] = (
            completion.get(
                "protocol_sha256"
            )
            ==
            protocol_sha
        )

        gates[
            "completion_schedule_sha"
        ] = (
            completion.get(
                "schedule_sha256"
            )
            ==
            schedule_sha
        )

    gates[
        "no_current_run_marker"
    ] = (
        not CURRENT_RUN_FILE.exists()
    )

    # ========================================================
    # 4. Enumerate all checkpoints.
    # ========================================================

    files = sorted(
        RUNS.rglob(
            "path_*.json"
        )
    )

    gates[
        "exactly_180_checkpoint_files"
    ] = (
        len(files)
        ==
        EXPECTED_RUNS
    )

    objects = []

    parse_failures = []

    for p in files:

        try:

            x = json.loads(
                p.read_text()
            )

            objects.append(
                (p, x)
            )

        except Exception as exc:

            parse_failures.append(
                (
                    str(p),
                    repr(exc),
                )
            )

    gates[
        "all_checkpoints_parse"
    ] = (
        len(parse_failures) == 0
    )

    statuses = [
        x.get("status")
        for _, x
        in objects
    ]

    gates[
        "all_status_completed"
    ] = (
        len(statuses)
        ==
        EXPECTED_RUNS
        and
        all(
            x == "completed"
            for x in statuses
        )
    )

    observed_ids = [
        x.get("run_id")
        for _, x
        in objects
    ]

    gates[
        "180_unique_checkpoint_run_ids"
    ] = (
        len(set(observed_ids))
        ==
        EXPECTED_RUNS
    )

    gates[
        "checkpoint_ids_equal_schedule"
    ] = (
        set(observed_ids)
        ==
        set(schedule_by_id)
    )

    # ========================================================
    # 5. Identity / frozen metadata.
    # ========================================================

    identity_failures = []
    protocol_failures = []

    ordinals = []

    realized_hash_rows = []

    counter_failures = []

    total_attempts = 0
    total_cap_hits = 0
    total_scenario_evals = 0

    for p, x in objects:

        rid = x.get(
            "run_id"
        )

        if rid not in schedule_by_id:
            identity_failures.append(
                (
                    str(p),
                    "run_id absent from schedule",
                )
            )
            continue

        expected = (
            schedule_by_id[
                rid
            ]
        )

        identity_fields = [
            (
                "ordinal",
                int(
                    x.get(
                        "ordinal",
                        -1,
                    )
                ),
                expected[
                    "ordinal"
                ],
            ),
            (
                "day",
                int(
                    x.get(
                        "day",
                        -1,
                    )
                ),
                expected[
                    "day"
                ],
            ),
            (
                "replicate",
                int(
                    x.get(
                        "replicate",
                        -1,
                    )
                ),
                expected[
                    "replicate"
                ],
            ),
            (
                "path_index",
                int(
                    x.get(
                        "path_index",
                        -1,
                    )
                ),
                expected[
                    "path_index"
                ],
            ),
            (
                "realized_seed",
                int(
                    x.get(
                        "realized_seed",
                        -1,
                    )
                ),
                expected[
                    "realized_seed"
                ],
            ),
            (
                "recourse_master_seed",
                int(
                    x.get(
                        "recourse_master_seed",
                        -1,
                    )
                ),
                expected[
                    "recourse_master_seed"
                ],
            ),
            (
                "route_file",
                str(
                    x.get(
                        "route_file"
                    )
                ),
                expected[
                    "route_file"
                ],
            ),
        ]

        for name, actual, wanted in identity_fields:

            if actual != wanted:
                identity_failures.append(
                    (
                        rid,
                        name,
                        actual,
                        wanted,
                    )
                )

        ordinals.append(
            int(
                x.get(
                    "ordinal",
                    -1,
                )
            )
        )

        if (
            x.get(
                "protocol_sha256"
            )
            !=
            protocol_sha
        ):
            protocol_failures.append(
                (
                    rid,
                    "protocol_sha256",
                )
            )

        if (
            x.get(
                "schedule_sha256"
            )
            !=
            schedule_sha
        ):
            protocol_failures.append(
                (
                    rid,
                    "schedule_sha256",
                )
            )

        if (
            int(
                x.get(
                    "conditional_scenarios",
                    -1,
                )
            )
            !=
            N_CONDITIONAL
        ):
            protocol_failures.append(
                (
                    rid,
                    "conditional_scenarios",
                )
            )

        if (
            int(
                x.get(
                    "target_nonnull_candidates",
                    -1,
                )
            )
            !=
            TARGET_CANDIDATES
        ):
            protocol_failures.append(
                (
                    rid,
                    "target_nonnull_candidates",
                )
            )

        if (
            int(
                x.get(
                    "maximum_operator_decisions",
                    -1,
                )
            )
            !=
            MAX_DECISIONS
        ):
            protocol_failures.append(
                (
                    rid,
                    "maximum_operator_decisions",
                )
            )

        if (
            x.get(
                "same_realized_path_hash"
            )
            is not True
        ):
            protocol_failures.append(
                (
                    rid,
                    "same_realized_path_hash",
                )
            )

        realized_hash_rows.append({
            "day":
                expected[
                    "day"
                ],

            "path_index":
                expected[
                    "path_index"
                ],

            "replicate":
                expected[
                    "replicate"
                ],

            "realized_path_hash":
                x.get(
                    "realized_path_hash"
                ),
        })

        # ====================================================
        # 6. ALNS bounded-search counter integrity.
        # ====================================================

        op = x.get(
            "operational",
            {},
        )

        replan_log = x.get(
            "replan_log",
            [],
        )

        attempts = int(
            op.get(
                "recourse_attempts",
                -1,
            )
        )

        total_attempts += max(
            attempts,
            0,
        )

        if attempts != len(
            replan_log
        ):
            counter_failures.append(
                (
                    rid,
                    "recourse_attempt_count",
                    attempts,
                    len(replan_log),
                )
            )

        ev = op.get(
            "evaluated_candidates_per_attempt",
            [],
        )

        dec = op.get(
            "operator_decisions_per_attempt",
            [],
        )

        nulls = op.get(
            "null_proposals_per_attempt",
            [],
        )

        sev = op.get(
            "scenario_evaluations_per_attempt",
            [],
        )

        cap = op.get(
            "decision_cap_hit_per_attempt",
            [],
        )

        lengths = [
            len(ev),
            len(dec),
            len(nulls),
            len(sev),
            len(cap),
        ]

        if not all(
            z == attempts
            for z in lengths
        ):

            counter_failures.append(
                (
                    rid,
                    "attempt_vector_lengths",
                    lengths,
                    attempts,
                )
            )

            continue

        inferred_cap_count = 0

        for j in range(
            attempts
        ):

            e = int(
                ev[j]
            )

            d = int(
                dec[j]
            )

            n = int(
                nulls[j]
            )

            s = int(
                sev[j]
            )

            c = bool(
                cap[j]
            )

            if not (
                0 <= e
                <=
                TARGET_CANDIDATES
            ):
                counter_failures.append(
                    (
                        rid,
                        j + 1,
                        "evaluated_candidates",
                        e,
                    )
                )

            if not (
                e <= d
                <=
                MAX_DECISIONS
            ):
                counter_failures.append(
                    (
                        rid,
                        j + 1,
                        "operator_decisions",
                        d,
                    )
                )

            if n != (
                d - e
            ):
                counter_failures.append(
                    (
                        rid,
                        j + 1,
                        "null_identity",
                        n,
                        d - e,
                    )
                )

            expected_scenario_evals = (
                N_CONDITIONAL
                *
                (
                    1
                    +
                    e
                )
            )

            if s != expected_scenario_evals:
                counter_failures.append(
                    (
                        rid,
                        j + 1,
                        "scenario_eval_identity",
                        s,
                        expected_scenario_evals,
                    )
                )

            inferred_cap = bool(
                e
                <
                TARGET_CANDIDATES
                and
                d
                ==
                MAX_DECISIONS
            )

            if c != inferred_cap:
                counter_failures.append(
                    (
                        rid,
                        j + 1,
                        "cap_identity",
                        c,
                        inferred_cap,
                    )
                )

            inferred_cap_count += int(
                inferred_cap
            )

            total_scenario_evals += s

        stored_cap_count = int(
            op.get(
                "decision_cap_terminations",
                -1,
            )
        )

        if (
            stored_cap_count
            !=
            inferred_cap_count
        ):
            counter_failures.append(
                (
                    rid,
                    "cap_count",
                    stored_cap_count,
                    inferred_cap_count,
                )
            )

        total_cap_hits += max(
            inferred_cap_count,
            0,
        )

        stored_total_scenario = int(
            op.get(
                "scenario_evaluations_total",
                -1,
            )
        )

        if (
            stored_total_scenario
            !=
            sum(
                int(v)
                for v
                in sev
            )
        ):
            counter_failures.append(
                (
                    rid,
                    "scenario_total",
                    stored_total_scenario,
                    sum(
                        int(v)
                        for v
                        in sev
                    ),
                )
            )

    gates[
        "checkpoint_identity_exact"
    ] = (
        len(identity_failures) == 0
    )

    gates[
        "frozen_metadata_exact"
    ] = (
        len(protocol_failures) == 0
    )

    gates[
        "ordinals_exact_1_to_180"
    ] = (
        sorted(ordinals)
        ==
        list(
            range(
                1,
                EXPECTED_RUNS + 1,
            )
        )
    )

    gates[
        "bounded_search_counters_consistent"
    ] = (
        len(counter_failures) == 0
    )

    # ========================================================
    # 7. CRN realized-path hashes.
    #
    # For fixed day/path, the three route replicates must
    # share the identical exogenous realized environment.
    # ========================================================

    hashes = pd.DataFrame(
        realized_hash_rows
    )

    crn_hash_counts = (
        hashes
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

    gates[
        "crn_realized_path_hash_exact"
    ] = bool(
        len(
            crn_hash_counts
        )
        ==
        EXPECTED_UNIQUE_ENVIRONMENTS
        and
        (
            crn_hash_counts
            ==
            1
        ).all()
    )

    # ========================================================
    # Final
    # ========================================================

    overall = all(
        gates.values()
    )

    report = {
        "stage":
            "R5-H post-execution integrity audit",

        "performance_aggregation_performed":
            False,

        "expected_runs":
            EXPECTED_RUNS,

        "checkpoint_files":
            len(files),

        "total_recourse_attempts":
            int(
                total_attempts
            ),

        "total_decision_cap_terminations":
            int(
                total_cap_hits
            ),

        "total_conditional_scenario_evaluations":
            int(
                total_scenario_evals
            ),

        "execution_manifest_entries":
            int(
                n_manifest
            ),

        "manifest_failures":
            manifest_failures,

        "parse_failures":
            parse_failures,

        "identity_failures":
            identity_failures,

        "protocol_failures":
            protocol_failures,

        "counter_failures":
            counter_failures,

        "gates":
            gates,

        "overall_pass":
            bool(
                overall
            ),
    }

    report_path = (
        OUT
        /
        "R5H_POSTEXECUTION_INTEGRITY_REPORT.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
        )
    )

    print("=" * 100)
    print(
        "R5-H POST-EXECUTION INTEGRITY AUDIT"
    )
    print("=" * 100)

    for key, value in gates.items():

        print(
            f"{key:50s}: "
            f"{'PASS' if value else 'FAIL'}"
        )

    print()
    print(
        "checkpoint files                    :",
        len(files),
    )

    print(
        "total recourse attempts             :",
        total_attempts,
    )

    print(
        "decision-cap terminations           :",
        total_cap_hits,
    )

    print(
        "conditional scenario evaluations    :",
        total_scenario_evals,
    )

    print()
    print(
        "PERFORMANCE AGGREGATION             : NOT PERFORMED"
    )

    print(
        "OVERALL POST-EXECUTION INTEGRITY    :",
        (
            "PASS"
            if overall
            else
            "FAIL"
        ),
    )

    print("=" * 100)

    if not overall:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
