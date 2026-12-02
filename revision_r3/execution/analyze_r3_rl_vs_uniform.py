from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd


RL_ROOT = Path(
    "R3_REWARDFIX_VAL5_OUTPUT"
)

UNIFORM_ROOT = Path(
    "R3_UNIFORM_CONTROL_OUTPUT"
)

PAIRS = [
    (
        "RL-FF-Mean",
        "Uniform-Mean-FFseed",
        "mean",
    ),
    (
        "RL-GRU-Mean",
        "Uniform-Mean-GRUseed",
        "mean",
    ),
    (
        "RL-FF-CVaR",
        "Uniform-CVaR-FFseed",
        "cvar",
    ),
    (
        "RL-GRU-CVaR",
        "Uniform-CVaR-GRUseed",
        "cvar",
    ),
]


def exact_signflip_pvalue(d):
    """
    Exact paired randomization test for the mean difference.
    Null: signs of paired differences are exchangeable.
    """
    d = np.asarray(d, dtype=float)

    obs = abs(d.mean())

    vals = []

    for signs in product(
        [-1.0, 1.0],
        repeat=len(d),
    ):
        vals.append(
            abs(
                (
                    d
                    *
                    np.asarray(signs)
                ).mean()
            )
        )

    vals = np.asarray(vals)

    return float(
        np.mean(
            vals >= obs - 1e-15
        )
    )


def bootstrap_mean_ci(
    d,
    seed=20260905,
    B=100000,
):
    d = np.asarray(d, dtype=float)

    rng = np.random.default_rng(seed)

    idx = rng.integers(
        0,
        len(d),
        size=(B, len(d)),
    )

    means = d[idx].mean(axis=1)

    return (
        float(
            np.quantile(
                means,
                0.025,
            )
        ),
        float(
            np.quantile(
                means,
                0.975,
            )
        ),
    )


rows = []

for r in range(1, 11):

    rl_file = (
        RL_ROOT
        /
        f"replicate_{r:02d}"
        /
        "summary.csv"
    )

    u_file = (
        UNIFORM_ROOT
        /
        f"replicate_{r:02d}"
        /
        "summary.csv"
    )

    if not rl_file.exists():
        raise FileNotFoundError(
            rl_file
        )

    if not u_file.exists():
        raise FileNotFoundError(
            u_file
        )

    rl = pd.read_csv(
        rl_file
    ).set_index("method")

    uu = pd.read_csv(
        u_file
    ).set_index("method")

    for rl_method, u_method, mode in PAIRS:

        objective_col = (
            "J_mean_test"
            if mode == "mean"
            else "J_cvar_test"
        )

        rows.append({
            "replicate":
                r,

            "rl_method":
                rl_method,

            "uniform_method":
                u_method,

            "mode":
                mode,

            "rl_objective":
                float(
                    rl.loc[
                        rl_method,
                        objective_col,
                    ]
                ),

            "uniform_objective":
                float(
                    uu.loc[
                        u_method,
                        objective_col,
                    ]
                ),

            "rl_tard_mean":
                float(
                    rl.loc[
                        rl_method,
                        "tard_mean",
                    ]
                ),

            "uniform_tard_mean":
                float(
                    uu.loc[
                        u_method,
                        "tard_mean",
                    ]
                ),

            "rl_cvar95":
                float(
                    rl.loc[
                        rl_method,
                        "tard_cvar95",
                    ]
                ),

            "uniform_cvar95":
                float(
                    uu.loc[
                        u_method,
                        "tard_cvar95",
                    ]
                ),

            "rl_distance_km":
                float(
                    rl.loc[
                        rl_method,
                        "distance_km",
                    ]
                ),

            "uniform_distance_km":
                float(
                    uu.loc[
                        u_method,
                        "distance_km",
                    ]
                ),

            "rl_search_evals":
                int(
                    rl.loc[
                        rl_method,
                        "search_scenario_evals",
                    ]
                ),

            "uniform_search_evals":
                int(
                    uu.loc[
                        u_method,
                        "search_scenario_evals",
                    ]
                ),
        })


df = pd.DataFrame(rows)

df["delta_objective"] = (
    df["rl_objective"]
    -
    df["uniform_objective"]
)

df["delta_tard_mean"] = (
    df["rl_tard_mean"]
    -
    df["uniform_tard_mean"]
)

df["delta_cvar95"] = (
    df["rl_cvar95"]
    -
    df["uniform_cvar95"]
)

df["delta_distance_km"] = (
    df["rl_distance_km"]
    -
    df["uniform_distance_km"]
)

df.to_csv(
    "R3_RL_VS_UNIFORM_PAIRED_RAW.csv",
    index=False,
)


summary_rows = []

for rl_method, u_method, mode in PAIRS:

    x = df[
        df["rl_method"]
        ==
        rl_method
    ].copy()

    d = x[
        "delta_objective"
    ].to_numpy()

    wins = int(
        (d < -1e-12).sum()
    )

    ties = int(
        (
            np.abs(d)
            <= 1e-12
        ).sum()
    )

    losses = int(
        (d > 1e-12).sum()
    )

    lo, hi = bootstrap_mean_ci(
        d
    )

    p_exact = exact_signflip_pvalue(
        d
    )

    rel_pct = (
        100.0
        *
        d.mean()
        /
        x[
            "uniform_objective"
        ].mean()
    )

    summary_rows.append({
        "rl_method":
            rl_method,

        "uniform_method":
            u_method,

        "mode":
            mode,

        "n":
            len(x),

        "rl_objective_mean":
            x[
                "rl_objective"
            ].mean(),

        "uniform_objective_mean":
            x[
                "uniform_objective"
            ].mean(),

        "mean_delta_RL_minus_uniform":
            d.mean(),

        "median_delta":
            np.median(d),

        "sd_delta":
            d.std(ddof=1),

        "bootstrap_CI95_low":
            lo,

        "bootstrap_CI95_high":
            hi,

        "exact_signflip_p":
            p_exact,

        "relative_delta_percent":
            rel_pct,

        "RL_wins":
            wins,

        "ties":
            ties,

        "RL_losses":
            losses,

        "delta_tard_mean":
            x[
                "delta_tard_mean"
            ].mean(),

        "delta_cvar95":
            x[
                "delta_cvar95"
            ].mean(),

        "delta_distance_km":
            x[
                "delta_distance_km"
            ].mean(),
    })


out = pd.DataFrame(
    summary_rows
)

out.to_csv(
    "R3_RL_VS_UNIFORM_SUMMARY.csv",
    index=False,
)


# ------------------------------------------------------------
# Fairness gate
# ------------------------------------------------------------

fair = (
    (df["rl_search_evals"] == 25100).all()
    and
    (
        df["uniform_search_evals"]
        ==
        25100
    ).all()
)

print(
    "=============================================="
)
print(
    "R3 LEARNED POLICY vs UNIFORM POLICY"
)
print(
    "=============================================="
)

print()
print(
    "PAIRED SEARCH-BUDGET GATE:",
    "PASS" if fair else "FAIL"
)

print()

for _, z in out.iterrows():

    print(
        "----------------------------------------------"
    )

    print(
        f'{z["rl_method"]}'
        f'  vs  '
        f'{z["uniform_method"]}'
    )

    print(
        f'RL objective mean      : '
        f'{z["rl_objective_mean"]:.6f}'
    )

    print(
        f'Uniform objective mean : '
        f'{z["uniform_objective_mean"]:.6f}'
    )

    print(
        f'Delta RL-Uniform       : '
        f'{z["mean_delta_RL_minus_uniform"]:+.6f}'
    )

    print(
        f'Relative delta         : '
        f'{z["relative_delta_percent"]:+.3f}%'
    )

    print(
        f'95% bootstrap CI       : '
        f'['
        f'{z["bootstrap_CI95_low"]:+.6f}, '
        f'{z["bootstrap_CI95_high"]:+.6f}'
        f']'
    )

    print(
        f'Exact sign-flip p      : '
        f'{z["exact_signflip_p"]:.6f}'
    )

    print(
        f'Wins / ties / losses   : '
        f'{int(z["RL_wins"])} / '
        f'{int(z["ties"])} / '
        f'{int(z["RL_losses"])}'
    )

    print(
        f'Delta tard mean        : '
        f'{z["delta_tard_mean"]:+.6f}'
    )

    print(
        f'Delta CVaR95           : '
        f'{z["delta_cvar95"]:+.6f}'
    )

    print(
        f'Delta distance km      : '
        f'{z["delta_distance_km"]:+.6f}'
    )


print()
print(
    "Raw paired data : "
    "R3_RL_VS_UNIFORM_PAIRED_RAW.csv"
)

print(
    "Summary         : "
    "R3_RL_VS_UNIFORM_SUMMARY.csv"
)

if not fair:
    raise SystemExit(1)
