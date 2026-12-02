from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(".")

CAL = Path(
    "R5H0C_FAST_V2_CALIBRATION_DAY1"
)

SELECTED_DAYS = [2, 5, 7]
REPLICATES = [1, 2, 3]

N_PATHS_PER_ROUTE_CONDITION = 20
N_CONDITIONAL = 100

TARGET_NONNULL_CANDIDATES = 250
MAX_OPERATOR_DECISIONS = 25000

TRIGGER_OMI = 0.55
MIN_REMAINING_CUSTOMERS = 2

CVaR_ALPHA = 0.95

LAMBDA_DISTANCE = 1.0
LAMBDA_TARDINESS = 2.0
LAMBDA_OVERWEIGHT = 10.0
LAMBDA_OVERVOLUME = 10.0

# ------------------------------------------------------------
# Deterministic seed schedule.
#
# Realized environment:
#   identical across the three preoperational route replicates
#   within a day/path index -> CRN across route conditions.
#
# Recourse:
#   distinct deterministic stream for every
#   day × replicate × realized path.
# ------------------------------------------------------------

REALIZED_SEED_BASE = 8_100_000
RECOURSE_SEED_BASE = 9_100_000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def realized_seed(day: int, path_index: int) -> int:
    return (
        REALIZED_SEED_BASE
        +
        day * 10_000
        +
        path_index
    )


def recourse_seed(
    day: int,
    replicate: int,
    path_index: int,
) -> int:
    return (
        RECOURSE_SEED_BASE
        +
        day * 100_000
        +
        replicate * 1_000
        +
        path_index
    )


def route_path(day: int, replicate: int) -> Path:
    return Path(
        "R4E1_NOMINAL_CROSSDAY_OUTPUT"
    ) / (
        f"day_{day:02d}"
    ) / (
        f"replicate_{replicate:02d}"
    ) / "routes" / "ALNS-CVaR.json"


def main():

    # ========================================================
    # Require completed computational calibration.
    # ========================================================

    calibration_report = (
        CAL /
        "R5H0C_FAST_V2_FINAL_REPORT.json"
    )

    if not calibration_report.exists():
        raise RuntimeError(
            "Missing finalized R5-H0C calibration report."
        )

    cal = json.loads(
        calibration_report.read_text()
    )

    if (
        int(
            cal[
                "selected_paths_per_route_condition"
            ]
        )
        !=
        N_PATHS_PER_ROUTE_CONDITION
    ):
        raise RuntimeError(
            "Frozen path count disagrees with calibration."
        )

    if (
        bool(
            cal[
                "runtime_selection_used_performance_results"
            ]
        )
        is not False
    ):
        raise RuntimeError(
            "Runtime selection provenance gate failed."
        )

    # ========================================================
    # Freeze all nine preoperational route conditions.
    # ========================================================

    routes = []

    for day in SELECTED_DAYS:
        for rep in REPLICATES:

            p = route_path(
                day,
                rep,
            )

            if not p.exists():
                raise RuntimeError(
                    f"Missing route: {p}"
                )

            routes.append({
                "day":
                    day,

                "replicate":
                    rep,

                "route_file":
                    str(p),

                "route_sha256":
                    sha256_file(p),
            })

    if len(routes) != 9:
        raise RuntimeError(
            "Expected exactly nine route conditions."
        )

    # ========================================================
    # Freeze 180 DDDAS conditions.
    # ========================================================

    schedule = []

    for day in SELECTED_DAYS:

        for path_index in range(
            1,
            N_PATHS_PER_ROUTE_CONDITION + 1,
        ):

            rs = realized_seed(
                day,
                path_index,
            )

            for rep in REPLICATES:

                schedule.append({
                    "day":
                        day,

                    "replicate":
                        rep,

                    "path_index":
                        path_index,

                    "realized_seed":
                        rs,

                    "recourse_master_seed":
                        recourse_seed(
                            day,
                            rep,
                            path_index,
                        ),

                    "route_file":
                        str(
                            route_path(
                                day,
                                rep,
                            )
                        ),
                })

    if len(schedule) != 180:
        raise RuntimeError(
            f"Expected 180 runs, got {len(schedule)}."
        )

    df = pd.DataFrame(
        schedule
    )

    # CRN gate:
    # for each day/path the same realized seed must be used
    # by all three route replicates.
    crn_counts = (
        df.groupby(
            [
                "day",
                "path_index",
            ]
        )[
            "realized_seed"
        ]
        .nunique()
    )

    if not (
        crn_counts == 1
    ).all():
        raise RuntimeError(
            "CRN realized-seed gate failed."
        )

    # Recourse streams must be unique.
    if (
        df[
            "recourse_master_seed"
        ].nunique()
        !=
        len(df)
    ):
        raise RuntimeError(
            "Recourse seed uniqueness gate failed."
        )

    # Realized streams:
    # 3 days × 20 paths = 60 unique realized environments.
    if (
        df[
            [
                "day",
                "path_index",
                "realized_seed",
            ]
        ]
        .drop_duplicates()
        .shape[0]
        !=
        60
    ):
        raise RuntimeError(
            "Realized-environment count gate failed."
        )

    df.to_csv(
        "R5H_CONFIRMATORY_SEED_SCHEDULE.csv",
        index=False,
    )

    protocol = {
        "stage":
            "R5-H confirmatory sequential DDDAS",

        "protocol_status":
            "FROZEN_BEFORE_CONFIRMATORY_EXECUTION",

        "confirmatory_performance_results_seen":
            False,

        "representative_day_selection": {
            "days":
                SELECTED_DAYS,

            "selection_stage":
                "R5-H0",

            "selection_used_DDDAS_results":
                False,

            "selection_used_R4_outcomes":
                False,

            "selection_method":
                (
                    "pre-R5 structural-feature "
                    "three-medoids selection"
                ),
        },

        "preoperational_route_conditions": {
            "method":
                "R4-E1 ALNS-CVaR",

            "replicates_per_day":
                3,

            "total_route_conditions":
                9,

            "routes":
                routes,
        },

        "realized_path_design": {
            "paths_per_route_condition":
                N_PATHS_PER_ROUTE_CONDITION,

            "unique_realized_paths_per_day":
                N_PATHS_PER_ROUTE_CONDITION,

            "total_unique_realized_environments":
                60,

            "total_DDDAS_runs":
                180,

            "CRN_rule":
                (
                    "For a fixed day and path index, "
                    "the identical realized exogenous "
                    "Hawkes path and OD base-travel-time "
                    "scenario seed is used for all three "
                    "preoperational route replicates."
                ),

            "static_DDDAS_pairing":
                (
                    "Static and DDDAS begin from the same "
                    "frozen route and are evaluated on the "
                    "same realized environment."
                ),
        },

        "trigger_protocol": {
            "decision_epoch":
                (
                    "immediately before starting a new arc "
                    "after any waiting/service"
                ),

            "observed_event_prefix":
                "Hawkes events strictly before departure",

            "trigger":
                "OMI only",

            "trigger_omi_threshold":
                TRIGGER_OMI,

            "episode_rule":
                (
                    "while armed, first observed departure "
                    "with OMI >= threshold opens an episode"
                ),

            "rearm_rule":
                (
                    "rearm after a subsequent observed "
                    "departure with OMI < threshold"
                ),

            "cooldown":
                None,

            "maximum_recourse_attempts_per_vehicle_per_episode":
                1,

            "minimum_remaining_customers":
                MIN_REMAINING_CUSTOMERS,

            "assignment_fixed":
                True,

            "executed_prefix_fixed":
                True,

            "current_node_fixed":
                True,

            "final_depot_fixed":
                True,
        },

        "conditional_recourse": {
            "scope":
                "triggered vehicle residual suffix",

            "interpretation":
                (
                    "local triggered-vehicle conditional "
                    "recourse; not exact fleet-level "
                    "conditional CVaR minimization"
                ),

            "conditional_scenarios":
                N_CONDITIONAL,

            "cvar_alpha":
                CVaR_ALPHA,

            "objective": {
                "distance_weight":
                    LAMBDA_DISTANCE,

                "tardiness_risk_weight":
                    LAMBDA_TARDINESS,

                "overweight_penalty":
                    LAMBDA_OVERWEIGHT,

                "overvolume_penalty":
                    LAMBDA_OVERVOLUME,
            },

            "search_stopping_rule": {
                "target_nonnull_evaluated_candidates":
                    TARGET_NONNULL_CANDIDATES,

                "maximum_operator_decisions":
                    MAX_OPERATOR_DECISIONS,

                "termination":
                    (
                        "first of target_nonnull_candidates "
                        "or operator_decision_cap"
                    ),

                "if_decision_cap_reached":
                    (
                        "return best suffix found up to "
                        "that point"
                    ),

                "scenario_evaluations_per_attempt":
                    (
                        "N_conditional * "
                        "(1 + actually evaluated "
                        "nonnull candidates)"
                    ),
            },

            "future_information_rule":
                (
                    "future Hawkes events are conditionally "
                    "simulated from the observed prefix; "
                    "completed OD base travel times remain "
                    "observed and unobserved OD base travel "
                    "times are resampled"
                ),
        },

        "realized_evaluation": {
            "primary_realized_metrics": [
                "distance",
                "tardiness",
                "J_realized = distance + 2*tardiness",
            ],

            "paired_contrast":
                (
                    "Delta = static - DDDAS; "
                    "positive values favor DDDAS"
                ),

            "additional_operational_outputs": [
                "episodes",
                "recourse attempts",
                "route changes",
                "evaluated candidates",
                "operator decisions",
                "decision-cap terminations",
                "scenario evaluations",
                "recourse runtime",
            ],

            "realized_CVaR_claim_allowed":
                False,
        },

        "inference": {
            "hierarchy":
                (
                    "realized paths and preoperational "
                    "route replicates are nested within day"
                ),

            "cross_instance_inferential_unit":
                "day",

            "number_of_deep_confirmatory_days":
                3,

            "interpretation":
                (
                    "R5-H is a deep sequential-recourse "
                    "analysis on three prospectively "
                    "selected representative days and "
                    "complements, rather than replaces, "
                    "the all-nine-day R4-E1 robustness "
                    "analysis."
                ),
        },

        "runtime_calibration": {
            "calibration_day":
                1,

            "calibration_day_excluded_from_confirmatory":
                True,

            "performance_metrics_used_for_runtime_selection":
                False,

            "pilot_paths":
                3,

            "maximum_observed_path_wall_seconds":
                cal[
                    "max_path_wall_seconds"
                ],

            "selected_paths_per_route_condition":
                cal[
                    "selected_paths_per_route_condition"
                ],

            "projected_hours_using_max_observed_pilot_wall":
                cal[
                    "projected_hours_using_max_pilot_wall"
                ],

            "planning_budget_hours":
                8.5,

            "hard_total_compute_limit_hours":
                10.0,
        },

        "seed_schedule_file":
            "R5H_CONFIRMATORY_SEED_SCHEDULE.csv",
    }

    Path(
        "R5H_CONFIRMATORY_PROTOCOL.json"
    ).write_text(
        json.dumps(
            protocol,
            indent=2,
        )
    )

    print("=" * 92)
    print(
        "R5-H CONFIRMATORY PROTOCOL FREEZE"
    )
    print("=" * 92)

    print(
        "selected days                 :",
        SELECTED_DAYS,
    )

    print(
        "route conditions              :",
        len(routes),
    )

    print(
        "paths / route condition       :",
        N_PATHS_PER_ROUTE_CONDITION,
    )

    print(
        "unique realized environments  :",
        60,
    )

    print(
        "DDDAS runs                    :",
        len(schedule),
    )

    print(
        "conditional N                 :",
        N_CONDITIONAL,
    )

    print(
        "target nonnull candidates     :",
        TARGET_NONNULL_CANDIDATES,
    )

    print(
        "operator-decision cap         :",
        MAX_OPERATOR_DECISIONS,
    )

    print(
        "CRN within day/path           : PASS"
    )

    print(
        "unique recourse seeds         : PASS"
    )

    print(
        "confirmatory performance seen : False"
    )

    print("=" * 92)


if __name__ == "__main__":
    main()
