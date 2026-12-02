from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


SOURCE = Path(
    "R4E_CROSSDAY_INITIAL_SOLUTIONS/"
    "R4E_CROSSDAY_INITIAL_SOLUTIONS_SUMMARY.csv"
)

OUT = Path(
    "R5H0_CONFIRMATORY_FREEZE"
)

FEATURES = [
    "n_customers",
    "regularized_fraction",
    "distance_km",
    "max_weight_utilization",
    "max_volume_utilization",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)
    return h.hexdigest()


def main():

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(
        SOURCE
    )

    # Day 1 is excluded because it was the R5
    # development/debugging environment.
    x = (
        df.loc[
            df["day"].between(2, 9),
            ["day"] + FEATURES,
        ]
        .copy()
        .sort_values("day")
        .reset_index(drop=True)
    )

    if len(x) != 8:
        raise RuntimeError(
            "Expected exactly Days 2--9."
        )

    if not np.isfinite(
        x[FEATURES]
        .to_numpy(float)
    ).all():
        raise RuntimeError(
            "Non-finite selection feature."
        )

    values = (
        x[FEATURES]
        .to_numpy(float)
    )

    mean = values.mean(
        axis=0
    )

    sd = values.std(
        axis=0,
        ddof=0,
    )

    if np.any(
        sd <= 0
    ):
        raise RuntimeError(
            "Zero-variance selection feature."
        )

    z = (
        values - mean
    ) / sd

    days = (
        x["day"]
        .astype(int)
        .tolist()
    )

    candidates = []

    for comb in itertools.combinations(
        range(len(days)),
        3,
    ):

        medoids = z[
            list(comb),
            :
        ]

        sqdist = (
            (
                z[:, None, :]
                -
                medoids[None, :, :]
            )
            ** 2
        ).sum(axis=2)

        objective = float(
            sqdist.min(axis=1).sum()
        )

        selected_days = tuple(
            days[i]
            for i in comb
        )

        candidates.append(
            (
                objective,
                selected_days,
            )
        )

    # Exact objective first; lexicographic day
    # tuple resolves numerical ties deterministically.
    candidates.sort(
        key=lambda q: (
            q[0],
            q[1],
        )
    )

    best_objective, selected = (
        candidates[0]
    )

    # Assign every day to nearest selected medoid.
    selected_indices = [
        days.index(d)
        for d in selected
    ]

    medoids = z[
        selected_indices,
        :
    ]

    sqdist = (
        (
            z[:, None, :]
            -
            medoids[None, :, :]
        )
        ** 2
    ).sum(axis=2)

    assignment_idx = (
        sqdist.argmin(axis=1)
    )

    assignments = []

    for i, day in enumerate(days):

        assignments.append({
            "day":
                int(day),

            "assigned_medoid_day":
                int(
                    selected[
                        assignment_idx[i]
                    ]
                ),

            "squared_standardized_distance":
                float(
                    sqdist[
                        i,
                        assignment_idx[i]
                    ]
                ),
        })

    standardized = x[
        ["day"]
    ].copy()

    for j, feature in enumerate(
        FEATURES
    ):

        standardized[
            f"z_{feature}"
        ] = z[:, j]

    standardized.to_csv(
        OUT /
        "R5H0_STANDARDIZED_SELECTION_FEATURES.csv",
        index=False,
    )

    pd.DataFrame(
        assignments
    ).to_csv(
        OUT /
        "R5H0_MEDOID_ASSIGNMENTS.csv",
        index=False,
    )

    ranked = pd.DataFrame(
        [
            {
                "rank":
                    rank + 1,
                "objective":
                    float(obj),
                "medoid_days":
                    " ".join(
                        map(str, ds)
                    ),
            }
            for rank, (
                obj,
                ds,
            )
            in enumerate(
                candidates
            )
        ]
    )

    ranked.to_csv(
        OUT /
        "R5H0_ALL_56_MEDOID_TRIPLETS.csv",
        index=False,
    )

    report = {
        "stage":
            "R5-H0 representative-day freeze",

        "selection_used_dddas_results":
            False,

        "selection_used_r4_stochastic_results":
            False,

        "day1_excluded_due_to_r5_development":
            True,

        "candidate_days":
            days,

        "features":
            FEATURES,

        "standardization":
            "population z score over Days 2--9",

        "selection_rule":
            (
                "exact exhaustive 3-medoids; "
                "minimum sum of squared Euclidean "
                "distance to nearest selected day"
            ),

        "tie_break":
            (
                "lexicographically smallest "
                "day tuple"
            ),

        "selected_days":
            list(
                map(int, selected)
            ),

        "objective":
            float(
                best_objective
            ),

        "source_csv_sha256":
            sha256_file(
                SOURCE
            ),
    }

    (
        OUT /
        "R5H0_DAY_SELECTION_REPORT.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
        )
    )

    print("=" * 82)
    print("R5-H0 REPRESENTATIVE-DAY FREEZE")
    print("=" * 82)

    print(
        "candidate days      :",
        days,
    )

    print(
        "features            :",
        ", ".join(
            FEATURES
        ),
    )

    print(
        "selected medoids    :",
        list(selected),
    )

    print(
        "medoid objective    :",
        f"{best_objective:.12f}",
    )

    print()

    print(
        "selection used DDDAS results : False"
    )

    print(
        "selection used R4 outcomes   : False"
    )

    print("=" * 82)


if __name__ == "__main__":
    main()
