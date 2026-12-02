from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from revision_pipeline.data import load_day_data
from revision_pipeline.stochastic import simulate_hawkes_ogata

from r4_matched_memory_FROZEN_R4A import (
    TARGET_MEAN_INTENSITY,
    EVENT_BETA,
    IMPACT_MU,
    IMPACT_BETA,
    IMPACT_ALPHA_JUMP,
    event_config,
)


# ============================================================
# R4-B ENVIRONMENTAL DIAGNOSTIC
# ============================================================

DAY = 1

ETAS = (
    0.00,
    0.15,
    0.35,
    0.55,
    0.70,
)

N_PATHS = 10_000
MASTER_SEED = 69001

OMI_THRESHOLDS = (
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
)

TIME_QUANTILES = (
    0.90,
    0.95,
    0.99,
)

EARLY_WINDOWS = (
    30.0,
    60.0,
    120.0,
)

BURST_WINDOWS = (
    2.0,
    5.0,
    10.0,
)


def omi_from_memory(m):
    m = np.asarray(m, dtype=float)
    return (
        m
        /
        (IMPACT_MU + m)
    )


def finite_start_expected_count(
    eta,
    horizon,
):
    """
    Expected N(H) for exponential Hawkes started with
    empty history and parametrized so that the stationary
    mean intensity is TARGET_MEAN_INTENSITY.
    """

    eta = float(eta)
    H = float(horizon)

    lam = TARGET_MEAN_INTENSITY

    if eta == 0.0:
        return lam * H

    decay = (
        EVENT_BETA
        *
        (1.0 - eta)
    )

    deficit = (
        lam
        *
        eta
        /
        decay
        *
        (
            1.0
            -
            math.exp(
                -decay * H
            )
        )
    )

    return (
        lam * H
        -
        deficit
    )


def max_events_in_window(
    events,
    width,
):
    events = np.asarray(
        events,
        dtype=float,
    )

    n = len(events)

    if n == 0:
        return 0

    left = 0
    best = 1

    for right in range(n):

        while (
            events[right]
            -
            events[left]
            >
            width
        ):
            left += 1

        best = max(
            best,
            right - left + 1,
        )

    return int(best)


def exact_exposure_path(
    events,
    horizon,
):
    """
    Exact time integrals for the fixed R4 impact kernel:

        m(t) = alpha sum exp[-beta(t-ti)]
        OMI(t) = m(t)/(mu + m(t))

    Events are assumed to lie in [0,H].

    Between events m(t) decays exponentially, so both
    integral m(t) dt and integral OMI(t) dt are analytic.
    """

    events = np.asarray(
        events,
        dtype=float,
    )

    events = events[
        (events >= 0.0)
        &
        (events <= horizon)
    ]

    beta = float(
        IMPACT_BETA
    )

    alpha = float(
        IMPACT_ALPHA_JUMP
    )

    mu = float(
        IMPACT_MU
    )

    prev_t = 0.0

    # m immediately AFTER prev_t if prev_t is an event.
    m_start = 0.0

    area_m = 0.0
    area_omi = 0.0

    max_m = 0.0

    interval_starts = []
    interval_durations = []

    def integrate_interval(
        m0,
        dt,
    ):
        if dt <= 0.0:
            return (
                0.0,
                0.0,
                m0,
            )

        decay = math.exp(
            -beta * dt
        )

        mend = (
            m0 * decay
        )

        int_m = (
            m0
            *
            (
                1.0 - decay
            )
            /
            beta
        )

        if m0 <= 0.0:
            int_omi = 0.0
        else:
            int_omi = (
                math.log(
                    (
                        mu + m0
                    )
                    /
                    (
                        mu + mend
                    )
                )
                /
                beta
            )

        return (
            int_m,
            int_omi,
            mend,
        )

    for ev in events:

        dt = float(
            ev - prev_t
        )

        interval_starts.append(
            m_start
        )

        interval_durations.append(
            dt
        )

        dm, do, m_pre = (
            integrate_interval(
                m_start,
                dt,
            )
        )

        area_m += dm
        area_omi += do

        # Event jump.
        m_start = (
            m_pre
            +
            alpha
        )

        max_m = max(
            max_m,
            m_start,
        )

        prev_t = float(ev)

    # Last interval to H.
    dt = float(
        horizon - prev_t
    )

    interval_starts.append(
        m_start
    )

    interval_durations.append(
        dt
    )

    dm, do, _ = (
        integrate_interval(
            m_start,
            dt,
        )
    )

    area_m += dm
    area_omi += do

    time_mean_m = (
        area_m / horizon
    )

    time_mean_omi = (
        area_omi / horizon
    )

    max_omi = (
        float(
            omi_from_memory(
                max_m
            )
        )
        if max_m > 0.0
        else 0.0
    )

    # Jensen gap for the concave OMI transformation.
    omi_of_mean_m = float(
        omi_from_memory(
            time_mean_m
        )
    )

    jensen_gap = (
        omi_of_mean_m
        -
        time_mean_omi
    )

    return {
        "area_memory":
            float(area_m),

        "area_omi":
            float(area_omi),

        "time_mean_memory":
            float(time_mean_m),

        "time_mean_omi":
            float(time_mean_omi),

        "max_memory":
            float(max_m),

        "max_omi":
            float(max_omi),

        "omi_of_mean_memory":
            float(omi_of_mean_m),

        "jensen_gap":
            float(jensen_gap),

        "interval_starts":
            np.asarray(
                interval_starts,
                dtype=float,
            ),

        "interval_durations":
            np.asarray(
                interval_durations,
                dtype=float,
            ),
    }


def duration_above_omi(
    interval_starts,
    interval_durations,
    threshold,
):
    """
    Exact amount of time with OMI(t) > threshold.
    """

    q = float(threshold)

    if q <= 0.0:
        m_threshold = 0.0
    elif q >= 1.0:
        return 0.0
    else:
        m_threshold = (
            IMPACT_MU
            *
            q
            /
            (1.0 - q)
        )

    starts = np.asarray(
        interval_starts,
        dtype=float,
    )

    durations = np.asarray(
        interval_durations,
        dtype=float,
    )

    if m_threshold <= 0.0:

        return float(
            durations[
                starts > 0.0
            ].sum()
        )

    mask = (
        starts
        >
        m_threshold
    )

    if not np.any(mask):
        return 0.0

    cross = (
        np.log(
            starts[mask]
            /
            m_threshold
        )
        /
        IMPACT_BETA
    )

    above = np.minimum(
        durations[mask],
        cross,
    )

    return float(
        np.maximum(
            above,
            0.0,
        ).sum()
    )


def pooled_time_quantile(
    interval_starts,
    interval_durations,
    probability,
):
    """
    Exact time-weighted OMI quantile obtained by solving

        P_time(OMI > q) = 1 - probability.
    """

    p = float(probability)

    total_time = float(
        np.sum(
            interval_durations
        )
    )

    target_above = (
        1.0 - p
    )

    frac_above_zero = (
        duration_above_omi(
            interval_starts,
            interval_durations,
            0.0,
        )
        /
        total_time
    )

    # Atom at OMI=0.
    if (
        target_above
        >=
        frac_above_zero
    ):
        return 0.0

    lo = 0.0
    hi = 1.0 - 1e-14

    for _ in range(80):

        mid = (
            0.5
            *
            (lo + hi)
        )

        frac = (
            duration_above_omi(
                interval_starts,
                interval_durations,
                mid,
            )
            /
            total_time
        )

        if frac > target_above:
            lo = mid
        else:
            hi = mid

    return float(
        0.5
        *
        (lo + hi)
    )


def validate_exact_integrator():
    """
    Numerical smoke check of the analytic exposure integrator.
    This is only a code-validity gate, not a scientific test.
    """

    H = 60.0

    events = np.asarray(
        [
            10.0,
            10.5,
            25.0,
            50.0,
        ],
        dtype=float,
    )

    exact = exact_exposure_path(
        events,
        H,
    )

    dt = 0.0005

    grid = (
        np.arange(
            int(H / dt),
            dtype=float,
        )
        +
        0.5
    ) * dt

    m = np.zeros_like(
        grid
    )

    for ev in events:

        mask = (
            grid > ev
        )

        m[mask] += (
            IMPACT_ALPHA_JUMP
            *
            np.exp(
                -IMPACT_BETA
                *
                (
                    grid[mask]
                    -
                    ev
                )
            )
        )

    omi_grid = (
        m
        /
        (
            IMPACT_MU
            +
            m
        )
    )

    numeric_m = float(
        m.mean()
    )

    numeric_omi = float(
        omi_grid.mean()
    )

    delta_m = abs(
        numeric_m
        -
        exact[
            "time_mean_memory"
        ]
    )

    delta_omi = abs(
        numeric_omi
        -
        exact[
            "time_mean_omi"
        ]
    )

    passed = (
        delta_m < 2e-5
        and
        delta_omi < 2e-5
    )

    return {
        "pass":
            bool(passed),

        "delta_time_mean_memory":
            float(delta_m),

        "delta_time_mean_omi":
            float(delta_omi),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        required=True,
    )

    parser.add_argument(
        "--out",
        default=(
            "R4B_ENVIRONMENT_DIAGNOSTIC_OUTPUT"
        ),
    )

    args = parser.parse_args()

    out = Path(args.out)

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    d = load_day_data(
        args.data_root,
        DAY,
    )

    horizon = float(
        d.orders.lat_min.max()
        +
        60.0
    )

    print(
        "=============================================="
    )
    print(
        "R4-B ENVIRONMENTAL DIAGNOSTIC"
    )
    print(
        "=============================================="
    )

    print(
        f"Day                  : {DAY}"
    )

    print(
        f"Horizon              : {horizon:.6f} min"
    )

    print(
        f"Paths / eta           : {N_PATHS}"
    )

    print(
        f"Stationary target rate: "
        f"{TARGET_MEAN_INTENSITY:.12f}"
    )

    print(
        "Fixed impact kernel  : "
        f"mu={IMPACT_MU}, "
        f"beta={IMPACT_BETA}, "
        f"alpha={IMPACT_ALPHA_JUMP}"
    )

    print()

    # ========================================================
    # Structural gate A: analytic exposure integrator
    # ========================================================

    integ_gate = (
        validate_exact_integrator()
    )

    print(
        "[G1] ANALYTIC EXPOSURE INTEGRATOR"
    )

    print(
        "delta mean memory:",
        f"{integ_gate['delta_time_mean_memory']:.3e}",
    )

    print(
        "delta mean OMI   :",
        f"{integ_gate['delta_time_mean_omi']:.3e}",
    )

    print(
        "G1:",
        "PASS"
        if integ_gate["pass"]
        else "FAIL",
    )

    if not integ_gate["pass"]:
        raise RuntimeError(
            "Analytic exposure integrator failed."
        )

    # Fixed stream seeds reused for every eta.
    root_seq = np.random.SeedSequence(
        MASTER_SEED
    )

    children = root_seq.spawn(
        N_PATHS
    )

    path_seeds = [
        int(
            ch.generate_state(
                1,
                dtype=np.uint64,
            )[0]
            %
            (2**63 - 1)
        )
        for ch in children
    ]

    all_path_rows = []
    summary_rows = []

    # ========================================================
    # Environmental simulation
    # ========================================================

    for eta in ETAS:

        print()
        print(
            "----------------------------------------------"
        )
        print(
            f"ETA = {eta:.2f}"
        )
        print(
            "----------------------------------------------"
        )

        cfg = event_config(
            eta,
            horizon,
        )

        counts = np.empty(
            N_PATHS,
            dtype=float,
        )

        first_event = np.full(
            N_PATHS,
            np.nan,
            dtype=float,
        )

        time_mean_m = np.empty(
            N_PATHS,
            dtype=float,
        )

        time_mean_omi = np.empty(
            N_PATHS,
            dtype=float,
        )

        max_omi = np.empty(
            N_PATHS,
            dtype=float,
        )

        jensen_gap = np.empty(
            N_PATHS,
            dtype=float,
        )

        max_burst = {
            w:
                np.empty(
                    N_PATHS,
                    dtype=float,
                )
            for w in BURST_WINDOWS
        }

        early_has_event = {
            w:
                np.zeros(
                    N_PATHS,
                    dtype=float,
                )
            for w in EARLY_WINDOWS
        }

        early_event_count = {
            w:
                np.zeros(
                    N_PATHS,
                    dtype=float,
                )
            for w in EARLY_WINDOWS
        }

        threshold_time = {
            q:
                np.empty(
                    N_PATHS,
                    dtype=float,
                )
            for q in OMI_THRESHOLDS
        }

        all_gaps = []

        pooled_interval_starts = []
        pooled_interval_durations = []

        for sid, seed in enumerate(
            path_seeds
        ):

            rng = np.random.default_rng(
                seed
            )

            events = simulate_hawkes_ogata(
                cfg,
                rng,
            )

            n = len(events)

            counts[sid] = n

            if n > 0:

                first_event[sid] = float(
                    events[0]
                )

            gaps = np.diff(
                events
            )

            if gaps.size > 0:

                all_gaps.append(
                    gaps
                )

            for w in EARLY_WINDOWS:

                ne = int(
                    np.sum(
                        events <= w
                    )
                )

                early_event_count[
                    w
                ][sid] = ne

                early_has_event[
                    w
                ][sid] = (
                    1.0
                    if ne > 0
                    else 0.0
                )

            for w in BURST_WINDOWS:

                max_burst[w][sid] = (
                    max_events_in_window(
                        events,
                        w,
                    )
                )

            exposure = exact_exposure_path(
                events,
                horizon,
            )

            time_mean_m[sid] = (
                exposure[
                    "time_mean_memory"
                ]
            )

            time_mean_omi[sid] = (
                exposure[
                    "time_mean_omi"
                ]
            )

            max_omi[sid] = (
                exposure[
                    "max_omi"
                ]
            )

            jensen_gap[sid] = (
                exposure[
                    "jensen_gap"
                ]
            )

            starts = exposure[
                "interval_starts"
            ]

            durations = exposure[
                "interval_durations"
            ]

            pooled_interval_starts.append(
                starts
            )

            pooled_interval_durations.append(
                durations
            )

            for q in OMI_THRESHOLDS:

                threshold_time[
                    q
                ][sid] = (
                    duration_above_omi(
                        starts,
                        durations,
                        q,
                    )
                    /
                    horizon
                )

            row = {
                "eta":
                    eta,

                "scenario_id":
                    sid,

                "seed":
                    seed,

                "event_count":
                    n,

                "first_event_min":
                    (
                        float(events[0])
                        if n > 0
                        else np.nan
                    ),

                "time_mean_memory":
                    time_mean_m[sid],

                "time_mean_omi":
                    time_mean_omi[sid],

                "max_omi":
                    max_omi[sid],

                "jensen_gap":
                    jensen_gap[sid],
            }

            for w in EARLY_WINDOWS:

                tag = int(w)

                row[
                    f"events_first_{tag}min"
                ] = (
                    early_event_count[
                        w
                    ][sid]
                )

            for w in BURST_WINDOWS:

                tag = int(w)

                row[
                    f"max_events_{tag}min"
                ] = (
                    max_burst[w][sid]
                )

            for q in OMI_THRESHOLDS:

                tag = str(
                    q
                ).replace(
                    ".",
                    "p",
                )

                row[
                    f"frac_time_omi_gt_{tag}"
                ] = (
                    threshold_time[
                        q
                    ][sid]
                )

            all_path_rows.append(
                row
            )

        pooled_starts = np.concatenate(
            pooled_interval_starts
        )

        pooled_durations = np.concatenate(
            pooled_interval_durations
        )

        if len(all_gaps):

            pooled_gaps = np.concatenate(
                all_gaps
            )

        else:

            pooled_gaps = np.asarray(
                [],
                dtype=float,
            )

        count_mean = float(
            counts.mean()
        )

        count_var = float(
            counts.var(ddof=1)
        )

        count_fano = (
            count_var
            /
            count_mean
            if count_mean > 0.0
            else np.nan
        )

        no_event_fraction = float(
            np.mean(
                counts == 0
            )
        )

        finite_theory_count = (
            finite_start_expected_count(
                eta,
                horizon,
            )
        )

        finite_theory_rate = (
            finite_theory_count
            /
            horizon
        )

        empirical_rate = (
            count_mean
            /
            horizon
        )

        # Inter-event clustering diagnostics.
        if pooled_gaps.size > 0:

            gap_mean = float(
                pooled_gaps.mean()
            )

            gap_median = float(
                np.median(
                    pooled_gaps
                )
            )

            gap_p10 = float(
                np.quantile(
                    pooled_gaps,
                    0.10,
                )
            )

            gap_p90 = float(
                np.quantile(
                    pooled_gaps,
                    0.90,
                )
            )

            gap_cv = float(
                pooled_gaps.std(
                    ddof=1
                )
                /
                pooled_gaps.mean()
            )

            close_2 = float(
                np.mean(
                    pooled_gaps <= 2.0
                )
            )

            close_5 = float(
                np.mean(
                    pooled_gaps <= 5.0
                )
            )

            close_10 = float(
                np.mean(
                    pooled_gaps <= 10.0
                )
            )

        else:

            gap_mean = np.nan
            gap_median = np.nan
            gap_p10 = np.nan
            gap_p90 = np.nan
            gap_cv = np.nan

            close_2 = np.nan
            close_5 = np.nan
            close_10 = np.nan

        time_quantiles = {}

        for p in TIME_QUANTILES:

            time_quantiles[p] = (
                pooled_time_quantile(
                    pooled_starts,
                    pooled_durations,
                    p,
                )
            )

        # Pooled exact time fractions.
        pooled_threshold_frac = {}

        total_pooled_time = float(
            pooled_durations.sum()
        )

        for q in OMI_THRESHOLDS:

            pooled_threshold_frac[q] = (
                duration_above_omi(
                    pooled_starts,
                    pooled_durations,
                    q,
                )
                /
                total_pooled_time
            )

        summary = {
            "eta":
                eta,

            "event_mu":
                cfg.mu,

            "event_beta":
                cfg.beta,

            "event_alpha_jump":
                cfg.alpha_jump,

            "stationary_target_rate":
                TARGET_MEAN_INTENSITY,

            "finite_start_theory_count":
                finite_theory_count,

            "finite_start_theory_rate":
                finite_theory_rate,

            "event_count_mean":
                count_mean,

            "event_count_sd":
                float(
                    counts.std(ddof=1)
                ),

            "event_count_variance":
                count_var,

            "event_count_fano":
                count_fano,

            "empirical_event_rate":
                empirical_rate,

            "fraction_no_events":
                no_event_fraction,

            "first_event_conditional_mean_min":
                float(
                    np.nanmean(
                        first_event
                    )
                ),

            "first_event_conditional_median_min":
                float(
                    np.nanmedian(
                        first_event
                    )
                ),

            "gap_mean_min":
                gap_mean,

            "gap_median_min":
                gap_median,

            "gap_p10_min":
                gap_p10,

            "gap_p90_min":
                gap_p90,

            "gap_cv":
                gap_cv,

            "successive_gap_le_2min":
                close_2,

            "successive_gap_le_5min":
                close_5,

            "successive_gap_le_10min":
                close_10,

            "time_mean_memory":
                float(
                    time_mean_m.mean()
                ),

            "time_mean_omi":
                float(
                    time_mean_omi.mean()
                ),

            "time_mean_omi_sd":
                float(
                    time_mean_omi.std(
                        ddof=1
                    )
                ),

            "max_omi_mean":
                float(
                    max_omi.mean()
                ),

            "max_omi_p95_across_paths":
                float(
                    np.quantile(
                        max_omi,
                        0.95,
                    )
                ),

            "jensen_gap_mean":
                float(
                    jensen_gap.mean()
                ),

            "jensen_gap_min":
                float(
                    jensen_gap.min()
                ),

            "omi_time_q90":
                time_quantiles[
                    0.90
                ],

            "omi_time_q95":
                time_quantiles[
                    0.95
                ],

            "omi_time_q99":
                time_quantiles[
                    0.99
                ],
        }

        for w in EARLY_WINDOWS:

            tag = int(w)

            summary[
                f"prob_event_by_{tag}min"
            ] = float(
                early_has_event[
                    w
                ].mean()
            )

            summary[
                f"mean_events_first_{tag}min"
            ] = float(
                early_event_count[
                    w
                ].mean()
            )

        for w in BURST_WINDOWS:

            tag = int(w)

            summary[
                f"mean_max_events_{tag}min"
            ] = float(
                max_burst[w].mean()
            )

            summary[
                f"p95_max_events_{tag}min"
            ] = float(
                np.quantile(
                    max_burst[w],
                    0.95,
                )
            )

        for q in OMI_THRESHOLDS:

            tag = str(
                q
            ).replace(
                ".",
                "p",
            )

            summary[
                f"frac_time_omi_gt_{tag}"
            ] = float(
                pooled_threshold_frac[
                    q
                ]
            )

        summary_rows.append(
            summary
        )

        print(
            f"count mean     = {count_mean:.4f}"
        )

        print(
            f"count Fano     = {count_fano:.4f}"
        )

        print(
            f"P(no events)   = {no_event_fraction:.4f}"
        )

        print(
            f"P(event <=60m) = "
            f"{early_has_event[60.0].mean():.4f}"
        )

        print(
            f"gap <=2m       = {close_2:.4f}"
        )

        print(
            f"gap <=5m       = {close_5:.4f}"
        )

        print(
            f"max events/5m  = "
            f"{max_burst[5.0].mean():.4f}"
        )

        print(
            f"E_time[m]      = "
            f"{time_mean_m.mean():.8f}"
        )

        print(
            f"E_time[OMI]    = "
            f"{time_mean_omi.mean():.8f}"
        )

        print(
            f"OMI time q95   = "
            f"{time_quantiles[0.95]:.8f}"
        )

        print(
            f"OMI time q99   = "
            f"{time_quantiles[0.99]:.8f}"
        )

        print(
            f"time OMI>0.5    = "
            f"{pooled_threshold_frac[0.50]:.4f}"
        )

        print(
            f"Jensen gap     = "
            f"{jensen_gap.mean():.8f}"
        )

    # ========================================================
    # Save
    # ========================================================

    path_df = pd.DataFrame(
        all_path_rows
    )

    summary_df = pd.DataFrame(
        summary_rows
    )

    path_df.to_csv(
        out
        /
        "R4B_PER_PATH_ENVIRONMENT.csv",
        index=False,
    )

    summary_df.to_csv(
        out
        /
        "R4B_ENVIRONMENT_SUMMARY.csv",
        index=False,
    )

    # ========================================================
    # Structural/environmental consistency checks
    # ========================================================

    g2_params = True

    for eta in ETAS:

        cfg = event_config(
            eta,
            horizon,
        )

        stationary = (
            cfg.mu
            /
            (1.0 - cfg.eta)
        )

        branching = (
            cfg.alpha_jump
            /
            cfg.beta
        )

        g2_params &= bool(
            np.isclose(
                stationary,
                TARGET_MEAN_INTENSITY,
                atol=1e-14,
                rtol=0.0,
            )
            and
            np.isclose(
                branching,
                eta,
                atol=1e-14,
                rtol=0.0,
            )
        )

    # Concavity implication should be non-negative pathwise,
    # apart from floating point tolerance.
    min_jensen = float(
        path_df[
            "jensen_gap"
        ].min()
    )

    g3_concavity = (
        min_jensen
        >=
        -1e-12
    )

    print()
    print(
        "=============================================="
    )

    print(
        "[G2] FIXED-MEAN HAWKES PARAMS:",
        "PASS"
        if g2_params
        else "FAIL",
    )

    print(
        "[G3] OMI CONCAVITY / JENSEN:",
        "PASS"
        if g3_concavity
        else "FAIL",
        f"(min gap={min_jensen:.3e})",
    )

    overall = bool(
        integ_gate["pass"]
        and
        g2_params
        and
        g3_concavity
    )

    print()
    print(
        "=============================================="
    )

    print(
        "R4-B ENVIRONMENTAL DIAGNOSTIC:",
        "PASS"
        if overall
        else "FAIL",
    )

    print(
        "=============================================="
    )

    # Compact output table.
    display_cols = [
        "eta",
        "event_count_mean",
        "event_count_fano",
        "fraction_no_events",
        "prob_event_by_60min",
        "successive_gap_le_2min",
        "successive_gap_le_5min",
        "mean_max_events_5min",
        "time_mean_memory",
        "time_mean_omi",
        "omi_time_q95",
        "omi_time_q99",
        "frac_time_omi_gt_0p5",
        "jensen_gap_mean",
    ]

    print()
    print(
        summary_df[
            display_cols
        ].to_string(
            index=False
        )
    )

    report = {
        "stage":
            "R4-B environmental diagnostic",

        "day":
            DAY,

        "horizon_min":
            horizon,

        "etas":
            list(ETAS),

        "n_paths_per_eta":
            N_PATHS,

        "master_seed":
            MASTER_SEED,

        "impact_kernel": {
            "mu":
                IMPACT_MU,

            "beta":
                IMPACT_BETA,

            "alpha_jump":
                IMPACT_ALPHA_JUMP,
        },

        "theoretical_note":
            (
                "OMI(m)=m/(mu+m) is concave for m>=0; "
                "OMI''(m)=-2mu/(mu+m)^3 < 0. "
                "Therefore temporal concentration of memory "
                "mass can reduce mean OMI through saturation."
            ),

        "gates": {
            "G1_analytic_integrator":
                bool(
                    integ_gate["pass"]
                ),

            "G2_parameterization":
                bool(
                    g2_params
                ),

            "G3_jensen_concavity":
                bool(
                    g3_concavity
                ),
        },

        "overall_pass":
            overall,
    }

    (
        out
        /
        "R4B_ENVIRONMENT_DIAGNOSTIC_REPORT.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
        )
    )

    if not overall:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
