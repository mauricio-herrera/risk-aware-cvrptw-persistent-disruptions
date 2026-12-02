from __future__ import annotations

import numpy as np

from revision_pipeline.scenarios import (
    Scenario,
    ScenarioBank,
)

from revision_pipeline.stochastic import (
    pert_sample,
    triangular_sample,
)

from r5_conditional_hawkes_FROZEN_R5C import (
    excitation_state,
    simulate_hawkes_from_state,
)


def sample_base_tt(
    d,
    cfg,
    rng,
):
    """
    Exact base-travel-time sampling semantics used by
    revision_pipeline.scenarios.generate_bank().
    """

    base = np.zeros(
        (
            d.n_nodes,
            d.n_nodes,
        ),
        dtype=float,
    )

    for i in range(
        d.n_nodes
    ):

        for j in range(
            d.n_nodes
        ):

            if i == j:
                continue

            lo = float(
                d.time_lower[i, j]
            )

            mo = float(
                d.time_mode[i, j]
            )

            hi = float(
                d.time_upper[i, j]
            )

            if cfg.method == "pert":

                base[i, j] = pert_sample(
                    lo,
                    mo,
                    hi,
                    cfg.pert_lambda,
                    rng,
                )

            else:

                base[i, j] = triangular_sample(
                    lo,
                    mo,
                    hi,
                    rng,
                )

    return base


def observed_arc_values_from_log(
    arc_log,
    t0,
    atol=1e-12,
):
    """
    Extract base travel-time realizations that are causally
    observable by t0.

    An arc becomes observed only after ARRIVAL, not merely
    after departure.

    Returns
    -------
    dict[(i,j)] -> realized base_tt_min
    """

    t0 = float(t0)

    observed = {}

    for row in arc_log:

        arrival = float(
            row["arrival_time"]
        )

        if arrival > t0 + atol:
            continue

        i = int(
            row["from_node"]
        )

        j = int(
            row["to_node"]
        )

        value = float(
            row["base_tt_min"]
        )

        key = (
            i,
            j,
        )

        if key in observed:

            if not np.isclose(
                observed[key],
                value,
                rtol=0.0,
                atol=1e-12,
            ):

                raise RuntimeError(
                    "Same OD arc revealed "
                    "inconsistent latent base TT."
                )

        observed[key] = value

    return observed


def generate_conditional_bank(
    d,
    hawkes,
    cfg,
    n,
    master_seed,
    t0,
    observed_events,
    observed_base_tt,
):
    """
    Generate a conditional ScenarioBank at absolute time t0.

    INFORMATION AVAILABLE TO THIS FUNCTION
    --------------------------------------
    1. Hawkes event prefix strictly before t0.
    2. Base travel-time realizations only for completed arcs.

    INFORMATION NOT AVAILABLE
    -------------------------
    - realized Hawkes future
    - realized base-TT values for unobserved arcs

    Conditional scenarios:
      * preserve observed Hawkes history;
      * continue Hawkes from the exact exponential state;
      * preserve observed base-TT arc values;
      * independently resample all unobserved OD values.
    """

    t0 = float(t0)

    if t0 < 0.0:

        raise ValueError(
            "t0 must be nonnegative."
        )

    if t0 > float(
        hawkes.horizon_min
    ):

        raise ValueError(
            "t0 exceeds Hawkes horizon."
        )

    prefix = np.asarray(
        observed_events,
        dtype=float,
    )

    if prefix.ndim != 1:

        raise ValueError(
            "observed_events must be 1D."
        )

    # Strong leakage gate:
    # caller may provide ONLY strictly observed events.
    if np.any(
        prefix >= t0
    ):

        raise ValueError(
            "observed_events contains "
            "event at/after conditioning time."
        )

    if prefix.size > 1:

        if np.any(
            np.diff(prefix) < 0.0
        ):

            raise ValueError(
                "observed_events must be sorted."
            )

    sx0 = excitation_state(
        prefix,
        t0,
        hawkes,
    )

    checked_observed = {}

    for key, value in (
        observed_base_tt.items()
    ):

        if (
            not isinstance(key, tuple)
            or
            len(key) != 2
        ):

            raise ValueError(
                "Observed arc key must be (i,j)."
            )

        i = int(key[0])
        j = int(key[1])

        if not (
            0 <= i < d.n_nodes
            and
            0 <= j < d.n_nodes
        ):

            raise ValueError(
                f"Observed arc outside network: {key}"
            )

        value = float(value)

        if not np.isfinite(
            value
        ):

            raise ValueError(
                "Observed base TT must be finite."
            )

        checked_observed[
            (i, j)
        ] = value

    seq = np.random.SeedSequence(
        master_seed
    )

    children = seq.spawn(
        n
    )

    out = []

    for sid, ch in enumerate(
        children
    ):

        rng = np.random.default_rng(
            ch
        )

        seed = int(
            ch.generate_state(
                1,
                dtype=np.uint64,
            )[0]
            %
            (2**63 - 1)
        )

        # Important:
        # base matrix is sampled FIRST, exactly as in
        # the canonical generate_bank().
        base = sample_base_tt(
            d,
            cfg,
            rng,
        )

        # Causally revealed arcs overwrite their fresh draws.
        for (
            i,
            j,
        ), value in (
            checked_observed.items()
        ):

            base[
                i,
                j,
            ] = value

        future = simulate_hawkes_from_state(
            hawkes,
            rng,
            t0=t0,
            sx0=sx0,
            horizon=float(
                hawkes.horizon_min
            ),
        )

        events = np.concatenate(
            (
                prefix,
                future,
            )
        )

        out.append(
            Scenario(
                sid,
                seed,
                events,
                base,
            )
        )

    return ScenarioBank(
        d.day,
        hawkes,
        cfg,
        out,
    )
