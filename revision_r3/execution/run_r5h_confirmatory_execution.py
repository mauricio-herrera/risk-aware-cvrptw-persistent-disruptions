from __future__ import annotations

import argparse
import copy
import hashlib
import json
import resource
import signal
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from revision_pipeline.config import (
    HawkesConfig,
    CouplingConfig,
    ScenarioConfig,
)

from revision_pipeline.data import (
    load_day_data,
)

from revision_pipeline.scenarios import (
    generate_bank,
)

from r5_sequential_core_FROZEN_R5B import (
    replay_static_sequential,
)

from r5g_sequential_dddas_FAST_R5H_FROZEN import (
    replay_sequential_dddas,
)


# ============================================================
# FROZEN R5-H EXECUTION CONSTANTS
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA_ROOT = (
    ROOT.parent
    /
    "For_GitHub"
    /
    "data"
)

PROTOCOL_FILE = (
    ROOT
    /
    "R5H_CONFIRMATORY_PROTOCOL.json"
)

SCHEDULE_FILE = (
    ROOT
    /
    "R5H_CONFIRMATORY_SEED_SCHEDULE.csv"
)

FREEZE_MANIFEST = (
    ROOT
    /
    "R5H_CONFIRMATORY_PROTOCOL_FREEZE_SHA256.txt"
)

STATIC_ENGINE_FILE = (
    ROOT
    /
    "r5_sequential_core_FROZEN_R5B.py"
)

DDDAS_ENGINE_FILE = (
    ROOT
    /
    "r5g_sequential_dddas_FAST_R5H_FROZEN.py"
)

OUT = (
    ROOT
    /
    "R5H_CONFIRMATORY_OUTPUT"
)

RUNS_DIR = (
    OUT
    /
    "runs"
)

CURRENT_RUN_FILE = (
    OUT
    /
    "CURRENT_RUN.json"
)

PROGRESS_FILE = (
    OUT
    /
    "R5H_EXECUTION_PROGRESS.csv"
)

COMPLETE_FILE = (
    OUT
    /
    "R5H_EXECUTION_COMPLETE.json"
)


SELECTED_DAYS = [2, 5, 7]
REPLICATES = [1, 2, 3]

N_PATHS_PER_DAY = 20
EXPECTED_RUNS = 180
EXPECTED_UNIQUE_ENVIRONMENTS = 60

N_CONDITIONAL = 100

TRIGGER_OMI = 0.55
MIN_REMAINING_CUSTOMERS = 2

TARGET_NONNULL_CANDIDATES = 250
MAX_OPERATOR_DECISIONS = 25000

CVaR_ALPHA = 0.95

LAMBDA_DISTANCE = 1.0
LAMBDA_TARDINESS = 2.0

# Execution safeguard only.
# A timeout aborts the experiment; it is NOT treated as
# a completed scientific observation.
PER_RUN_TIMEOUT_SECONDS = 600

# Conservative confirmatory compute stop.
# This is below the frozen 10-hour absolute limit.
HARD_CONFIRMATORY_DDDAS_HOURS = 9.0
HARD_CONFIRMATORY_DDDAS_SECONDS = (
    HARD_CONFIRMATORY_DDDAS_HOURS
    *
    3600.0
)

HEARTBEAT_SECONDS = 30


class RunTimeout(RuntimeError):
    pass


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(path: Path) -> str:

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def jsonable(x):

    if isinstance(
        x,
        dict,
    ):
        return {
            str(k): jsonable(v)
            for k, v in x.items()
        }

    if isinstance(
        x,
        (list, tuple),
    ):
        return [
            jsonable(v)
            for v in x
        ]

    if isinstance(
        x,
        np.ndarray,
    ):
        return x.tolist()

    if isinstance(
        x,
        np.generic,
    ):
        return x.item()

    if isinstance(
        x,
        Path,
    ):
        return str(x)

    return x


def atomic_json(
    path: Path,
    obj,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tmp = Path(
        str(path)
        +
        ".tmp"
    )

    tmp.write_text(
        json.dumps(
            jsonable(obj),
            indent=2,
        )
    )

    tmp.replace(
        path
    )


def atomic_csv(
    path: Path,
    df: pd.DataFrame,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tmp = Path(
        str(path)
        +
        ".tmp"
    )

    df.to_csv(
        tmp,
        index=False,
    )

    tmp.replace(
        path
    )


def process_peak_rss_gb():

    x = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss

    # Current canonical platform is macOS:
    # ru_maxrss is bytes.
    return float(
        x
    ) / (
        1024.0 ** 3
    )


# ============================================================
# FREEZE / DESIGN VALIDATION
# ============================================================

def verify_freeze_manifest():

    if not FREEZE_MANIFEST.exists():
        raise RuntimeError(
            "Missing R5-H freeze manifest."
        )

    failures = []

    checked = 0

    for raw in (
        FREEZE_MANIFEST
        .read_text()
        .splitlines()
    ):

        line = raw.strip()

        if not line:
            continue

        parts = line.split(
            maxsplit=1
        )

        if len(parts) != 2:
            failures.append(
                (
                    line,
                    "malformed manifest line",
                )
            )
            continue

        expected = (
            parts[0]
            .strip()
        )

        rel = (
            parts[1]
            .strip()
        )

        p = ROOT / rel

        if not p.exists():
            failures.append(
                (
                    rel,
                    "missing",
                )
            )
            continue

        actual = sha256_file(
            p
        )

        checked += 1

        if actual != expected:
            failures.append(
                (
                    rel,
                    (
                        f"expected={expected} "
                        f"actual={actual}"
                    ),
                )
            )

    if failures:

        print(
            "FREEZE MANIFEST FAILURES"
        )

        for item in failures:
            print(
                "  ",
                item,
            )

        raise RuntimeError(
            "Frozen R5-H artifacts changed."
        )

    return checked


def run_id_from_values(
    day,
    replicate,
    path_index,
):

    return (
        f"D{int(day):02d}"
        f"_R{int(replicate):02d}"
        f"_P{int(path_index):03d}"
    )


def checkpoint_path(
    day,
    replicate,
    path_index,
):

    return (
        RUNS_DIR
        /
        f"day_{int(day):02d}"
        /
        f"replicate_{int(replicate):02d}"
        /
        (
            f"path_"
            f"{int(path_index):03d}.json"
        )
    )


def validate_design():

    n_manifest = (
        verify_freeze_manifest()
    )

    if not PROTOCOL_FILE.exists():
        raise RuntimeError(
            "Missing R5-H protocol."
        )

    if not SCHEDULE_FILE.exists():
        raise RuntimeError(
            "Missing R5-H seed schedule."
        )

    protocol = json.loads(
        PROTOCOL_FILE.read_text()
    )

    schedule = pd.read_csv(
        SCHEDULE_FILE
    )

    gates = {}

    gates[
        "freeze_manifest_entries"
    ] = (
        n_manifest == 11
    )

    gates[
        "protocol_frozen_status"
    ] = (
        protocol.get(
            "protocol_status"
        )
        ==
        "FROZEN_BEFORE_CONFIRMATORY_EXECUTION"
    )

    gates[
        "performance_unseen_at_freeze"
    ] = (
        protocol.get(
            "confirmatory_performance_results_seen"
        )
        is False
    )

    gates[
        "schedule_180_rows"
    ] = (
        len(schedule)
        ==
        EXPECTED_RUNS
    )

    gates[
        "days_exact"
    ] = (
        sorted(
            schedule[
                "day"
            ]
            .astype(int)
            .unique()
            .tolist()
        )
        ==
        SELECTED_DAYS
    )

    gates[
        "replicates_exact"
    ] = (
        sorted(
            schedule[
                "replicate"
            ]
            .astype(int)
            .unique()
            .tolist()
        )
        ==
        REPLICATES
    )

    paths_per_day = (
        schedule
        .groupby(
            "day"
        )[
            "path_index"
        ]
        .nunique()
        .to_dict()
    )

    gates[
        "20_paths_each_day"
    ] = all(
        int(
            paths_per_day.get(
                day,
                0,
            )
        )
        ==
        N_PATHS_PER_DAY
        for day
        in SELECTED_DAYS
    )

    gates[
        "rows_per_day_60"
    ] = all(
        int(
            (
                schedule[
                    schedule[
                        "day"
                    ]
                    ==
                    day
                ]
            ).shape[0]
        )
        ==
        60
        for day
        in SELECTED_DAYS
    )

    unique_envs = (
        schedule[
            [
                "day",
                "path_index",
                "realized_seed",
            ]
        ]
        .drop_duplicates()
        .shape[0]
    )

    gates[
        "60_unique_environments"
    ] = (
        unique_envs
        ==
        EXPECTED_UNIQUE_ENVIRONMENTS
    )

    gates[
        "180_unique_recourse_seeds"
    ] = (
        schedule[
            "recourse_master_seed"
        ].nunique()
        ==
        EXPECTED_RUNS
    )

    crn = (
        schedule
        .groupby(
            [
                "day",
                "path_index",
            ]
        )[
            "realized_seed"
        ]
        .nunique()
    )

    gates[
        "crn_within_day_path"
    ] = bool(
        (
            crn == 1
        ).all()
    )

    # --------------------------------------------------------
    # Verify the nine frozen route files against protocol SHA.
    # --------------------------------------------------------

    route_protocol = {}

    for item in (
        protocol[
            "preoperational_route_conditions"
        ][
            "routes"
        ]
    ):

        key = (
            int(
                item[
                    "day"
                ]
            ),
            int(
                item[
                    "replicate"
                ]
            ),
        )

        route_protocol[
            key
        ] = {
            "route_file":
                item[
                    "route_file"
                ],

            "route_sha256":
                item[
                    "route_sha256"
                ],
        }

    gates[
        "nine_protocol_routes"
    ] = (
        len(
            route_protocol
        )
        ==
        9
    )

    route_hash_ok = True
    schedule_route_ok = True

    for _, row in (
        schedule.iterrows()
    ):

        day = int(
            row[
                "day"
            ]
        )

        rep = int(
            row[
                "replicate"
            ]
        )

        key = (
            day,
            rep,
        )

        if key not in route_protocol:
            route_hash_ok = False
            schedule_route_ok = False
            continue

        rel = str(
            row[
                "route_file"
            ]
        )

        protocol_rel = str(
            route_protocol[
                key
            ][
                "route_file"
            ]
        )

        if rel != protocol_rel:
            schedule_route_ok = False

        p = ROOT / rel

        if not p.exists():
            route_hash_ok = False
            continue

        actual = sha256_file(
            p
        )

        expected = (
            route_protocol[
                key
            ][
                "route_sha256"
            ]
        )

        if actual != expected:
            route_hash_ok = False

    gates[
        "schedule_route_paths_match_protocol"
    ] = (
        schedule_route_ok
    )

    gates[
        "all_route_hashes_match_protocol"
    ] = (
        route_hash_ok
    )

    # --------------------------------------------------------
    # Existing outputs, if any, must belong to this exact freeze.
    # --------------------------------------------------------

    protocol_sha = sha256_file(
        PROTOCOL_FILE
    )

    schedule_sha = sha256_file(
        SCHEDULE_FILE
    )

    completed = 0
    incomplete = 0
    mismatched = 0

    schedule_lookup = {}

    for _, row in (
        schedule.iterrows()
    ):

        rid = run_id_from_values(
            row[
                "day"
            ],
            row[
                "replicate"
            ],
            row[
                "path_index"
            ],
        )

        schedule_lookup[
            rid
        ] = row

    if RUNS_DIR.exists():

        for p in (
            RUNS_DIR
            .rglob(
                "path_*.json"
            )
        ):

            x = json.loads(
                p.read_text()
            )

            status = x.get(
                "status"
            )

            if status == "completed":
                completed += 1
            else:
                incomplete += 1

            rid = x.get(
                "run_id"
            )

            if rid not in schedule_lookup:
                mismatched += 1
                continue

            r = schedule_lookup[
                rid
            ]

            identity_ok = (
                int(
                    x.get(
                        "day",
                        -1,
                    )
                )
                ==
                int(
                    r[
                        "day"
                    ]
                )
                and
                int(
                    x.get(
                        "replicate",
                        -1,
                    )
                )
                ==
                int(
                    r[
                        "replicate"
                    ]
                )
                and
                int(
                    x.get(
                        "path_index",
                        -1,
                    )
                )
                ==
                int(
                    r[
                        "path_index"
                    ]
                )
                and
                int(
                    x.get(
                        "realized_seed",
                        -1,
                    )
                )
                ==
                int(
                    r[
                        "realized_seed"
                    ]
                )
                and
                int(
                    x.get(
                        "recourse_master_seed",
                        -1,
                    )
                )
                ==
                int(
                    r[
                        "recourse_master_seed"
                    ]
                )
                and
                x.get(
                    "protocol_sha256"
                )
                ==
                protocol_sha
                and
                x.get(
                    "schedule_sha256"
                )
                ==
                schedule_sha
            )

            if not identity_ok:
                mismatched += 1

    gates[
        "no_mismatched_existing_checkpoints"
    ] = (
        mismatched == 0
    )

    gates[
        "no_incomplete_existing_checkpoints"
    ] = (
        incomplete == 0
    )

    gates[
        "no_stale_current_run_marker"
    ] = (
        not CURRENT_RUN_FILE.exists()
    )

    overall = all(
        gates.values()
    )

    return {
        "protocol":
            protocol,

        "schedule":
            schedule,

        "gates":
            gates,

        "overall":
            overall,

        "completed_existing":
            completed,

        "incomplete_existing":
            incomplete,

        "mismatched_existing":
            mismatched,

        "protocol_sha256":
            protocol_sha,

        "schedule_sha256":
            schedule_sha,

        "static_engine_sha256":
            sha256_file(
                STATIC_ENGINE_FILE
            ),

        "dddas_engine_sha256":
            sha256_file(
                DDDAS_ENGINE_FILE
            ),
    }


# ============================================================
# EXECUTION HELPERS
# ============================================================

def timeout_handler(
    signum,
    frame,
):
    raise RunTimeout(
        "Per-run DDDAS timeout reached."
    )


def heartbeat_worker(
    stop_event,
    run_id,
    start,
    cumulative_before,
):

    heartbeat_log = (
        OUT
        /
        "R5H_HEARTBEAT.log"
    )

    while not stop_event.wait(
        HEARTBEAT_SECONDS
    ):

        elapsed = (
            time.perf_counter()
            -
            start
        )

        msg = (
            f"{utc_now()} "
            f"{run_id} "
            f"elapsed={elapsed:.1f}s "
            f"cumulative_dddas="
            f"{cumulative_before + elapsed:.1f}s "
            f"peak_rss="
            f"{process_peak_rss_gb():.3f}GB"
        )

        print(
            "HEARTBEAT",
            msg,
            flush=True,
        )

        with heartbeat_log.open(
            "a"
        ) as f:
            f.write(
                msg
                +
                "\n"
            )


def run_dddas_with_timeout(
    run_id,
    routes,
    d,
    scenario,
    hawkes,
    coupling,
    scenario_cfg,
    recourse_seed,
    cumulative_before,
):

    remaining_global = (
        HARD_CONFIRMATORY_DDDAS_SECONDS
        -
        cumulative_before
    )

    if remaining_global <= 60.0:
        raise RuntimeError(
            "Global confirmatory compute safeguard reached. "
            "Do not alter sample size or continue automatically."
        )

    effective_timeout = min(
        float(
            PER_RUN_TIMEOUT_SECONDS
        ),
        float(
            remaining_global
            -
            30.0
        ),
    )

    if effective_timeout <= 0:
        raise RuntimeError(
            "No global compute budget remains."
        )

    start = time.perf_counter()

    stop_event = threading.Event()

    thread = threading.Thread(
        target=heartbeat_worker,
        args=(
            stop_event,
            run_id,
            start,
            cumulative_before,
        ),
        daemon=True,
    )

    thread.start()

    old_handler = signal.signal(
        signal.SIGALRM,
        timeout_handler,
    )

    signal.setitimer(
        signal.ITIMER_REAL,
        effective_timeout,
    )

    try:

        result = replay_sequential_dddas(
            copy.deepcopy(
                routes
            ),
            d,
            scenario,
            hawkes,
            coupling,
            replanning=True,
            scenario_cfg=
                scenario_cfg,
            trigger_omi=
                TRIGGER_OMI,
            minimum_remaining_customers=
                MIN_REMAINING_CUSTOMERS,
            conditional_search_scenarios=
                N_CONDITIONAL,
            recourse_master_seed=
                int(
                    recourse_seed
                ),
        )

    finally:

        signal.setitimer(
            signal.ITIMER_REAL,
            0,
        )

        signal.signal(
            signal.SIGALRM,
            old_handler,
        )

        stop_event.set()

        thread.join(
            timeout=2.0
        )

    wall = (
        time.perf_counter()
        -
        start
    )

    return (
        result,
        wall,
        effective_timeout,
    )


def summarize_recourse(
    result,
):

    log = list(
        result[
            "replan_log"
        ]
    )

    evaluated = [
        int(
            x.get(
                "evaluated_candidates",
                0,
            )
        )
        for x
        in log
    ]

    decisions = [
        int(
            x.get(
                "operator_decisions",
                0,
            )
        )
        for x
        in log
    ]

    nulls = [
        int(
            x.get(
                "null_proposals",
                0,
            )
        )
        for x
        in log
    ]

    scenario_evals = [
        int(
            x.get(
                "scenario_evals",
                0,
            )
        )
        for x
        in log
    ]

    recourse_runtime = [
        float(
            x.get(
                "recourse_runtime_s",
                0.0,
            )
        )
        for x
        in log
    ]

    cap_hits = []

    for ev, dec in zip(
        evaluated,
        decisions,
    ):

        cap_hits.append(
            bool(
                ev
                <
                TARGET_NONNULL_CANDIDATES
                and
                dec
                >=
                MAX_OPERATOR_DECISIONS
            )
        )

    return {
        "recourse_attempts":
            int(
                len(log)
            ),

        "scenario_evaluations_total":
            int(
                sum(
                    scenario_evals
                )
            ),

        "operator_decisions_total":
            int(
                sum(
                    decisions
                )
            ),

        "null_proposals_total":
            int(
                sum(
                    nulls
                )
            ),

        "evaluated_candidates_total":
            int(
                sum(
                    evaluated
                )
            ),

        "decision_cap_terminations":
            int(
                sum(
                    cap_hits
                )
            ),

        "evaluated_candidates_per_attempt":
            evaluated,

        "operator_decisions_per_attempt":
            decisions,

        "null_proposals_per_attempt":
            nulls,

        "scenario_evaluations_per_attempt":
            scenario_evals,

        "recourse_runtime_s_per_attempt":
            recourse_runtime,

        "decision_cap_hit_per_attempt":
            cap_hits,
    }


def completed_dddas_seconds():

    total = 0.0

    if not RUNS_DIR.exists():
        return total

    for p in (
        RUNS_DIR
        .rglob(
            "path_*.json"
        )
    ):

        x = json.loads(
            p.read_text()
        )

        if x.get(
            "status"
        ) == "completed":

            total += float(
                x[
                    "dddas_wall_seconds"
                ]
            )

    return total


def rebuild_progress():

    rows = []

    if RUNS_DIR.exists():

        for p in sorted(
            RUNS_DIR.rglob(
                "path_*.json"
            )
        ):

            x = json.loads(
                p.read_text()
            )

            rows.append({
                "run_id":
                    x.get(
                        "run_id"
                    ),

                "day":
                    x.get(
                        "day"
                    ),

                "replicate":
                    x.get(
                        "replicate"
                    ),

                "path_index":
                    x.get(
                        "path_index"
                    ),

                "status":
                    x.get(
                        "status"
                    ),

                "dddas_wall_seconds":
                    x.get(
                        "dddas_wall_seconds"
                    ),

                "recourse_attempts":
                    x.get(
                        "operational",
                        {},
                    ).get(
                        "recourse_attempts"
                    ),

                "decision_cap_terminations":
                    x.get(
                        "operational",
                        {},
                    ).get(
                        "decision_cap_terminations"
                    ),
            })

    df = pd.DataFrame(
        rows
    )

    atomic_csv(
        PROGRESS_FILE,
        df,
    )


# ============================================================
# MAIN EXECUTION
# ============================================================

def execute_confirmatory(
    validation,
):

    if not validation[
        "overall"
    ]:
        raise RuntimeError(
            "Pre-execution validation failed."
        )

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    RUNS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if CURRENT_RUN_FILE.exists():
        raise RuntimeError(
            "A stale CURRENT_RUN marker exists. "
            "Do not repeat that run automatically."
        )

    schedule = (
        validation[
            "schedule"
        ]
        .copy()
    )

    protocol = (
        validation[
            "protocol"
        ]
    )

    route_sha_map = {}

    for item in (
        protocol[
            "preoperational_route_conditions"
        ][
            "routes"
        ]
    ):

        route_sha_map[
            (
                int(
                    item[
                        "day"
                    ]
                ),
                int(
                    item[
                        "replicate"
                    ]
                ),
            )
        ] = (
            item[
                "route_sha256"
            ]
        )

    day_cache = {}
    route_cache = {}
    scenario_cache = {}

    initial_completed = int(
        validation[
            "completed_existing"
        ]
    )

    cumulative = (
        completed_dddas_seconds()
    )

    print("=" * 100)
    print(
        "R5-H CONFIRMATORY SEQUENTIAL DDDAS EXECUTION"
    )
    print("=" * 100)

    print(
        "frozen protocol SHA256 :",
        validation[
            "protocol_sha256"
        ],
    )

    print(
        "frozen schedule SHA256 :",
        validation[
            "schedule_sha256"
        ],
    )

    print(
        "scheduled runs         :",
        EXPECTED_RUNS,
    )

    print(
        "already completed      :",
        initial_completed,
    )

    print(
        "conditional N          :",
        N_CONDITIONAL,
    )

    print(
        "target candidates      :",
        TARGET_NONNULL_CANDIDATES,
    )

    print(
        "operator decision cap  :",
        MAX_OPERATOR_DECISIONS,
    )

    print(
        "per-run watchdog       :",
        PER_RUN_TIMEOUT_SECONDS,
        "s",
    )

    print(
        "global DDDAS safeguard :",
        HARD_CONFIRMATORY_DDDAS_HOURS,
        "h",
    )

    print(
        "performance display    : SUPPRESSED DURING EXECUTION"
    )

    print("=" * 100)

    completed_now = 0

    for ordinal, (_, row) in enumerate(
        schedule.iterrows(),
        start=1,
    ):

        day = int(
            row[
                "day"
            ]
        )

        replicate = int(
            row[
                "replicate"
            ]
        )

        path_index = int(
            row[
                "path_index"
            ]
        )

        realized_seed = int(
            row[
                "realized_seed"
            ]
        )

        recourse_seed = int(
            row[
                "recourse_master_seed"
            ]
        )

        route_rel = str(
            row[
                "route_file"
            ]
        )

        rid = run_id_from_values(
            day,
            replicate,
            path_index,
        )

        cp = checkpoint_path(
            day,
            replicate,
            path_index,
        )

        if cp.exists():

            existing = json.loads(
                cp.read_text()
            )

            if existing.get(
                "status"
            ) == "completed":

                print(
                    f"[{ordinal:03d}/{EXPECTED_RUNS}] "
                    f"{rid} SKIP completed",
                    flush=True,
                )

                continue

            raise RuntimeError(
                f"{rid}: non-completed checkpoint exists. "
                "Do not overwrite or rerun automatically."
            )

        if (
            cumulative
            >=
            HARD_CONFIRMATORY_DDDAS_SECONDS
        ):
            raise RuntimeError(
                "Global confirmatory DDDAS safeguard reached. "
                "Experiment remains incomplete."
            )

        # ----------------------------------------------------
        # Load immutable day data.
        # ----------------------------------------------------

        if day not in day_cache:

            day_cache[
                day
            ] = load_day_data(
                str(
                    DATA_ROOT
                ),
                day,
            )

        d = day_cache[
            day
        ]

        # ----------------------------------------------------
        # Frozen route.
        # ----------------------------------------------------

        route_key = (
            day,
            replicate,
        )

        if route_key not in route_cache:

            route_path = (
                ROOT
                /
                route_rel
            )

            actual_route_sha = (
                sha256_file(
                    route_path
                )
            )

            expected_route_sha = (
                route_sha_map[
                    route_key
                ]
            )

            if (
                actual_route_sha
                !=
                expected_route_sha
            ):
                raise RuntimeError(
                    f"{rid}: route SHA changed."
                )

            route_cache[
                route_key
            ] = json.loads(
                route_path.read_text()
            )

        routes = route_cache[
            route_key
        ]

        # ----------------------------------------------------
        # Nominal Hawkes/coupling.
        # ----------------------------------------------------

        horizon = float(
            d.orders.lat_min.max()
            +
            60.0
        )

        hawkes = HawkesConfig(
            mu=0.01,
            beta=0.60,
            eta=0.35,
            horizon_min=horizon,
        )

        coupling = CouplingConfig(
            kappa=0.90,
        )

        scenario_cfg = ScenarioConfig(
            method="pert",
            pert_lambda=4.0,
        )

        # ----------------------------------------------------
        # CRN realized environment.
        #
        # Same day/path seed is shared across all three
        # preoperational route replicates.
        # ----------------------------------------------------

        scenario_key = (
            day,
            path_index,
            realized_seed,
        )

        if scenario_key not in scenario_cache:

            scenario_cache[
                scenario_key
            ] = generate_bank(
                d,
                hawkes,
                scenario_cfg,
                1,
                realized_seed,
            ).scenarios[0]

        scenario = scenario_cache[
            scenario_key
        ]

        print(
            f"[{ordinal:03d}/{EXPECTED_RUNS}] "
            f"{rid} START "
            f"cumulative_dddas={cumulative:.1f}s",
            flush=True,
        )

        # ----------------------------------------------------
        # Static counterfactual on exact same environment.
        # ----------------------------------------------------

        t_static = time.perf_counter()

        static = replay_static_sequential(
            copy.deepcopy(
                routes
            ),
            d,
            scenario,
            hawkes,
            coupling,
        )

        static_wall = (
            time.perf_counter()
            -
            t_static
        )

        # ----------------------------------------------------
        # Persistent current-run marker.
        # ----------------------------------------------------

        marker = {
            "run_id":
                rid,

            "day":
                day,

            "replicate":
                replicate,

            "path_index":
                path_index,

            "realized_seed":
                realized_seed,

            "recourse_master_seed":
                recourse_seed,

            "started_utc":
                utc_now(),

            "protocol_sha256":
                validation[
                    "protocol_sha256"
                ],

            "schedule_sha256":
                validation[
                    "schedule_sha256"
                ],
        }

        atomic_json(
            CURRENT_RUN_FILE,
            marker,
        )

        try:

            (
                dddas,
                dddas_wall,
                effective_timeout,
            ) = run_dddas_with_timeout(
                rid,
                routes,
                d,
                scenario,
                hawkes,
                coupling,
                scenario_cfg,
                recourse_seed,
                cumulative,
            )

        except RunTimeout as exc:

            failure = {
                **marker,

                "status":
                    "timeout",

                "ended_utc":
                    utc_now(),

                "per_run_timeout_seconds":
                    PER_RUN_TIMEOUT_SECONDS,

                "message":
                    str(exc),
            }

            atomic_json(
                cp,
                failure,
            )

            if CURRENT_RUN_FILE.exists():
                CURRENT_RUN_FILE.unlink()

            rebuild_progress()

            print(
                f"{rid} TIMEOUT. "
                "Confirmatory execution aborted.",
                flush=True,
            )

            raise SystemExit(2)

        except Exception as exc:

            failure = {
                **marker,

                "status":
                    "error",

                "ended_utc":
                    utc_now(),

                "exception_type":
                    type(
                        exc
                    ).__name__,

                "message":
                    str(exc),
            }

            atomic_json(
                cp,
                failure,
            )

            if CURRENT_RUN_FILE.exists():
                CURRENT_RUN_FILE.unlink()

            rebuild_progress()

            raise

        # ----------------------------------------------------
        # Causal/environment integrity.
        # ----------------------------------------------------

        if (
            static[
                "realized_path_hash"
            ]
            !=
            dddas[
                "realized_path_hash"
            ]
        ):

            failure = {
                **marker,

                "status":
                    "integrity_failure",

                "ended_utc":
                    utc_now(),

                "message":
                    (
                        "Static and DDDAS realized path "
                        "hashes differ."
                    ),
            }

            atomic_json(
                cp,
                failure,
            )

            if CURRENT_RUN_FILE.exists():
                CURRENT_RUN_FILE.unlink()

            rebuild_progress()

            raise RuntimeError(
                f"{rid}: realized path hash mismatch."
            )

        # ----------------------------------------------------
        # Frozen realized objective.
        # Capacity assignment remains fixed/feasible.
        # ----------------------------------------------------

        static_D = float(
            static[
                "distance"
            ]
        )

        static_T = float(
            static[
                "tardiness"
            ]
        )

        dddas_D = float(
            dddas[
                "distance"
            ]
        )

        dddas_T = float(
            dddas[
                "tardiness"
            ]
        )

        static_J = (
            LAMBDA_DISTANCE
            *
            static_D
            +
            LAMBDA_TARDINESS
            *
            static_T
        )

        dddas_J = (
            LAMBDA_DISTANCE
            *
            dddas_D
            +
            LAMBDA_TARDINESS
            *
            dddas_T
        )

        delta_D = (
            static_D
            -
            dddas_D
        )

        delta_T = (
            static_T
            -
            dddas_T
        )

        delta_J = (
            static_J
            -
            dddas_J
        )

        operational = (
            summarize_recourse(
                dddas
            )
        )

        # ----------------------------------------------------
        # Atomic scientific checkpoint.
        # ----------------------------------------------------

        checkpoint = {
            "stage":
                "R5-H confirmatory sequential DDDAS",

            "status":
                "completed",

            "run_id":
                rid,

            "ordinal":
                ordinal,

            "day":
                day,

            "replicate":
                replicate,

            "path_index":
                path_index,

            "realized_seed":
                realized_seed,

            "recourse_master_seed":
                recourse_seed,

            "route_file":
                route_rel,

            "route_sha256":
                route_sha_map[
                    route_key
                ],

            "protocol_sha256":
                validation[
                    "protocol_sha256"
                ],

            "schedule_sha256":
                validation[
                    "schedule_sha256"
                ],

            "static_engine_sha256":
                validation[
                    "static_engine_sha256"
                ],

            "dddas_engine_sha256":
                validation[
                    "dddas_engine_sha256"
                ],

            "conditional_scenarios":
                N_CONDITIONAL,

            "target_nonnull_candidates":
                TARGET_NONNULL_CANDIDATES,

            "maximum_operator_decisions":
                MAX_OPERATOR_DECISIONS,

            "trigger_omi":
                TRIGGER_OMI,

            "cvar_alpha":
                CVaR_ALPHA,

            "realized_path_hash":
                static[
                    "realized_path_hash"
                ],

            "same_realized_path_hash":
                True,

            "static_metrics": {
                "distance":
                    static_D,

                "tardiness":
                    static_T,

                "J_realized":
                    float(
                        static_J
                    ),

                "on_time":
                    float(
                        static[
                            "on_time"
                        ]
                    ),

                "max_tardiness":
                    float(
                        static[
                            "max_tardiness"
                        ]
                    ),

                "omi_exposure_mean":
                    float(
                        static[
                            "omi_exposure_mean"
                        ]
                    ),

                "omi_exposure_max":
                    float(
                        static[
                            "omi_exposure_max"
                        ]
                    ),

                "served":
                    int(
                        static[
                            "served"
                        ]
                    ),

                "late":
                    int(
                        static[
                            "late"
                        ]
                    ),

                "n_arcs":
                    int(
                        static[
                            "n_arcs"
                        ]
                    ),
            },

            "dddas_metrics": {
                "distance":
                    dddas_D,

                "tardiness":
                    dddas_T,

                "J_realized":
                    float(
                        dddas_J
                    ),

                "on_time":
                    float(
                        dddas[
                            "on_time"
                        ]
                    ),

                "max_tardiness":
                    float(
                        dddas[
                            "max_tardiness"
                        ]
                    ),

                "omi_exposure_mean":
                    float(
                        dddas[
                            "omi_exposure_mean"
                        ]
                    ),

                "omi_exposure_max":
                    float(
                        dddas[
                            "omi_exposure_max"
                        ]
                    ),

                "served":
                    int(
                        dddas[
                            "served"
                        ]
                    ),

                "late":
                    int(
                        dddas[
                            "late"
                        ]
                    ),

                "n_arcs":
                    int(
                        dddas[
                            "n_arcs"
                        ]
                    ),
            },

            # Positive values favor DDDAS.
            "paired_contrasts": {
                "delta_distance_static_minus_dddas":
                    float(
                        delta_D
                    ),

                "delta_tardiness_static_minus_dddas":
                    float(
                        delta_T
                    ),

                "delta_J_static_minus_dddas":
                    float(
                        delta_J
                    ),

                "delta_max_tardiness_static_minus_dddas":
                    float(
                        static[
                            "max_tardiness"
                        ]
                        -
                        dddas[
                            "max_tardiness"
                        ]
                    ),

                "delta_on_time_dddas_minus_static":
                    float(
                        dddas[
                            "on_time"
                        ]
                        -
                        static[
                            "on_time"
                        ]
                    ),
            },

            "operational":
                operational,

            "episodes_opened":
                int(
                    dddas[
                        "episodes_opened"
                    ]
                ),

            "route_changes":
                int(
                    dddas[
                        "route_changes"
                    ]
                ),

            "static_wall_seconds":
                float(
                    static_wall
                ),

            "dddas_wall_seconds":
                float(
                    dddas_wall
                ),

            "effective_watchdog_seconds":
                float(
                    effective_timeout
                ),

            "process_peak_rss_gb_at_completion":
                float(
                    process_peak_rss_gb()
                ),

            "started_utc":
                marker[
                    "started_utc"
                ],

            "ended_utc":
                utc_now(),

            # Full forensic logs retained for reproducibility.
            "static_arc_log":
                static[
                    "arc_log"
                ],

            "static_service_log":
                static[
                    "service_log"
                ],

            "dddas_arc_log":
                dddas[
                    "arc_log"
                ],

            "dddas_service_log":
                dddas[
                    "service_log"
                ],

            "replan_log":
                dddas[
                    "replan_log"
                ],

            "episode_log":
                dddas[
                    "episode_log"
                ],

            "final_routes":
                dddas[
                    "final_routes"
                ],
        }

        atomic_json(
            cp,
            checkpoint,
        )

        if CURRENT_RUN_FILE.exists():
            CURRENT_RUN_FILE.unlink()

        cumulative += float(
            dddas_wall
        )

        completed_now += 1

        rebuild_progress()

        print(
            f"[{ordinal:03d}/{EXPECTED_RUNS}] "
            f"{rid} COMPLETE "
            f"wall={dddas_wall:.3f}s "
            f"attempts="
            f"{operational['recourse_attempts']} "
            f"caps="
            f"{operational['decision_cap_terminations']} "
            f"cumulative_dddas={cumulative:.1f}s",
            flush=True,
        )

    # ========================================================
    # Completion integrity.
    # ========================================================

    completed_paths = list(
        RUNS_DIR.rglob(
            "path_*.json"
        )
    )

    completed_objects = [
        json.loads(
            p.read_text()
        )
        for p in completed_paths
    ]

    good = [
        x
        for x
        in completed_objects
        if x.get(
            "status"
        )
        ==
        "completed"
    ]

    if len(good) != EXPECTED_RUNS:

        raise RuntimeError(
            f"Execution ended with {len(good)} "
            f"completed runs; expected {EXPECTED_RUNS}."
        )

    completion = {
        "stage":
            "R5-H confirmatory execution",

        "status":
            "COMPLETE",

        "completed_utc":
            utc_now(),

        "expected_runs":
            EXPECTED_RUNS,

        "completed_runs":
            len(
                good
            ),

        "unique_realized_environments":
            EXPECTED_UNIQUE_ENVIRONMENTS,

        "conditional_scenarios":
            N_CONDITIONAL,

        "protocol_sha256":
            validation[
                "protocol_sha256"
            ],

        "schedule_sha256":
            validation[
                "schedule_sha256"
            ],

        "static_engine_sha256":
            validation[
                "static_engine_sha256"
            ],

        "dddas_engine_sha256":
            validation[
                "dddas_engine_sha256"
            ],

        "cumulative_dddas_wall_seconds":
            float(
                sum(
                    float(
                        x[
                            "dddas_wall_seconds"
                        ]
                    )
                    for x
                    in good
                )
            ),

        "performance_aggregation_performed":
            False,
    }

    atomic_json(
        COMPLETE_FILE,
        completion,
    )

    rebuild_progress()

    print("=" * 100)
    print(
        "R5-H EXECUTION COMPLETE"
    )
    print(
        "completed runs :",
        len(
            good
        ),
    )
    print(
        "performance aggregation : NOT YET PERFORMED"
    )
    print("=" * 100)


def main():

    parser = argparse.ArgumentParser()

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--validate-only",
        action="store_true",
    )

    group.add_argument(
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    validation = (
        validate_design()
    )

    print("=" * 100)
    print(
        "R5-H CONFIRMATORY PRE-EXECUTION VALIDATION"
    )
    print("=" * 100)

    for key, value in (
        validation[
            "gates"
        ].items()
    ):

        print(
            f"{key:48s}: "
            f"{'PASS' if value else 'FAIL'}"
        )

    print()
    print(
        "existing completed checkpoints :",
        validation[
            "completed_existing"
        ],
    )

    print(
        "existing incomplete checkpoints:",
        validation[
            "incomplete_existing"
        ],
    )

    print(
        "mismatched checkpoints         :",
        validation[
            "mismatched_existing"
        ],
    )

    print(
        "protocol SHA256                :",
        validation[
            "protocol_sha256"
        ],
    )

    print(
        "schedule SHA256                :",
        validation[
            "schedule_sha256"
        ],
    )

    print(
        "static engine SHA256           :",
        validation[
            "static_engine_sha256"
        ],
    )

    print(
        "DDDAS engine SHA256            :",
        validation[
            "dddas_engine_sha256"
        ],
    )

    print()
    print(
        "OVERALL PRE-EXECUTION VALIDATION:",
        (
            "PASS"
            if validation[
                "overall"
            ]
            else
            "FAIL"
        ),
    )

    print("=" * 100)

    if not validation[
        "overall"
    ]:
        raise SystemExit(1)

    if args.validate_only:

        print()
        print(
            "VALIDATION ONLY — "
            "NO CONFIRMATORY SCENARIO WAS EXECUTED."
        )

        return

    execute_confirmatory(
        validation
    )


if __name__ == "__main__":
    main()
