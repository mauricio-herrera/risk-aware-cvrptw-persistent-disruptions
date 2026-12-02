from __future__ import annotations

import math
import numpy as np


def excitation_state(
    observed_events,
    t,
    cfg,
):
    """
    Unscaled exponential Hawkes state

        s(t) = sum_{ti < t} exp[-beta (t-ti)]

    matching the canonical strict-prefix convention.
    """

    p = np.asarray(
        observed_events,
        dtype=float,
    )

    t = float(t)

    p = p[p < t]

    if p.size == 0:
        return 0.0

    return float(
        np.exp(
            -float(cfg.beta)
            *
            (t - p)
        ).sum()
    )


def memory_from_state(
    sx,
    cfg,
):
    """
    Canonical excitation contribution:

        m(t) = alpha_jump * s(t)
    """

    return float(
        cfg.alpha_jump
        *
        float(sx)
    )


def intensity_from_state(
    sx,
    cfg,
):
    """
    lambda(t) = mu + alpha_jump * s(t)
    """

    return float(
        cfg.mu
        +
        cfg.alpha_jump
        *
        float(sx)
    )


def omi_from_state(
    sx,
    cfg,
):
    """
    OMI(t) = m(t)/(mu+m(t))
    """

    m = memory_from_state(
        sx,
        cfg,
    )

    den = float(
        cfg.mu + m
    )

    if den <= 1e-15:
        return 0.0

    return float(
        m / den
    )


def simulate_hawkes_from_state(
    cfg,
    rng,
    t0,
    sx0,
    horizon=None,
):
    """
    Exact Ogata continuation of the exponential Hawkes process.

    Parameters
    ----------
    t0:
        Current absolute time.

    sx0:
        Observed exponential state

            sum_{ti<t0} exp[-beta(t0-ti)]

    horizon:
        Absolute terminal time. Defaults to cfg.horizon_min.

    Returns
    -------
    np.ndarray
        FUTURE event times only, strictly greater than t0.

    No pre-t0 event list is needed once sx0 is supplied:
    the exponential Hawkes kernel is Markovian in sx.
    """

    cfg.validate()

    mu = float(
        cfg.mu
    )

    a = float(
        cfg.alpha_jump
    )

    b = float(
        cfg.beta
    )

    H = (
        float(cfg.horizon_min)
        if horizon is None
        else float(horizon)
    )

    t = float(t0)
    sx = float(sx0)

    if sx < -1e-15:
        raise ValueError(
            "sx0 must be nonnegative."
        )

    sx = max(
        sx,
        0.0,
    )

    if H <= t:
        return np.empty(
            0,
            dtype=float,
        )

    events = []

    while t < H:

        upper = (
            mu
            +
            a * sx
        )

        if upper <= 0.0:
            break

        u = max(
            float(rng.random()),
            1e-15,
        )

        cand = (
            t
            -
            math.log(u)
            /
            upper
        )

        if cand > H:
            break

        # Deterministic decay of all existing excitation.
        sx *= math.exp(
            -b
            *
            (cand - t)
        )

        actual = (
            mu
            +
            a * sx
        )

        if (
            float(rng.random())
            <=
            actual
            /
            max(
                upper,
                1e-15,
            )
        ):

            events.append(
                cand
            )

            # A new Hawkes event adds one unit to s.
            sx += 1.0

        t = cand

    out = np.asarray(
        events,
        dtype=float,
    )

    if out.size:

        if not np.all(
            out > float(t0)
        ):
            raise RuntimeError(
                "Conditional simulator generated "
                "an event at/before conditioning time."
            )

        if not np.all(
            out <= H
        ):
            raise RuntimeError(
                "Conditional simulator exceeded horizon."
            )

    return out


def analytic_no_event_probability(
    cfg,
    sx0,
    delta,
):
    """
    Probability of NO Hawkes event in (t0,t0+delta]
    conditional on state sx0 at t0.

    Until the first event,

      lambda(u) =
        mu + alpha*sx0*exp(-beta*u)

    therefore

      P(N(delta)=0)
       = exp[
           -mu*delta
           -alpha*sx0*(1-exp(-beta*delta))/beta
         ].
    """

    mu = float(
        cfg.mu
    )

    a = float(
        cfg.alpha_jump
    )

    b = float(
        cfg.beta
    )

    sx0 = float(
        sx0
    )

    delta = float(
        delta
    )

    if delta < 0:
        raise ValueError(
            "delta must be nonnegative."
        )

    integrated = (
        mu * delta
        +
        (
            a
            *
            sx0
            *
            (
                1.0
                -
                math.exp(
                    -b * delta
                )
            )
            /
            b
        )
    )

    return float(
        math.exp(
            -integrated
        )
    )
