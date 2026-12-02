from __future__ import annotations

import numpy as np

from revision_pipeline.config import HawkesConfig
from revision_pipeline.stochastic import omi, multiplier
from run_r2a_day1 import cvar


# ============================================================
# R4-A matched-memory protocol
# ============================================================

NOMINAL_MU = 0.01
NOMINAL_BETA = 0.60
NOMINAL_ETA = 0.35

TARGET_MEAN_INTENSITY = (
    NOMINAL_MU
    /
    (1.0 - NOMINAL_ETA)
)

# Event generation:
# eta varies, stationary mean intensity remains fixed.

EVENT_BETA = NOMINAL_BETA

# Operational impact:
# frozen at the nominal R3 Hawkes/OMI kernel.
#
# Therefore eta controls event clustering only.
# It does NOT change the impact of a realized event.

IMPACT_MU = NOMINAL_MU
IMPACT_BETA = NOMINAL_BETA
IMPACT_ETA = NOMINAL_ETA
IMPACT_ALPHA_JUMP = (
    IMPACT_ETA
    *
    IMPACT_BETA
)


def event_config(
    eta: float,
    horizon_min: float,
) -> HawkesConfig:

    eta = float(eta)

    mu = (
        TARGET_MEAN_INTENSITY
        *
        (1.0 - eta)
    )

    return HawkesConfig(
        mu=mu,
        beta=EVENT_BETA,
        eta=eta,
        horizon_min=float(horizon_min),
    )


def impact_config(
    horizon_min: float,
) -> HawkesConfig:

    return HawkesConfig(
        mu=IMPACT_MU,
        beta=IMPACT_BETA,
        eta=IMPACT_ETA,
        horizon_min=float(horizon_min),
    )


def simulate_matched(
    routes,
    d,
    scenario,
    bank,
    coupling,
    impact_hawkes,
):
    """
    Exact R3 route simulation semantics, except that:

      bank.hawkes
          controls how disruption events were generated;

      impact_hawkes
          controls how realized events affect OMI/travel time.

    This separation permits a true memory ablation:
    eta=0 still generates operationally consequential events.
    """

    o = d.orders

    eat = o.eat_min.to_numpy(float)
    lat = o.lat_min.to_numpy(float)
    service = (
        o.service_time_min
        .to_numpy(float)
    )

    total_tard = 0.0
    total_dist = 0.0
    max_tard = 0.0

    late = 0
    served = 0

    exposures = []

    for route in routes:

        if (
            int(route[0]) != 0
            or
            int(route[-1]) != 0
        ):
            raise ValueError(
                "Every route must start and end "
                "at depot 0."
            )

        t = 0.0
        prev = 0

        for node_raw in route[1:]:

            node = int(node_raw)

            # Same R3 semantics:
            # actual arc departure is after service
            # at the previous customer.
            departure = (
                t
                if prev == 0
                else
                t
                +
                float(
                    service[prev - 1]
                )
            )

            current_omi = omi(
                scenario.events,
                departure,
                impact_hawkes,
            )

            exposures.append(
                current_omi
            )

            travel = (
                float(
                    scenario
                    .base_tt_min[
                        prev,
                        node,
                    ]
                )
                *
                multiplier(
                    scenario.events,
                    departure,
                    impact_hawkes,
                    coupling,
                )
            )

            t = departure + travel

            total_dist += float(
                d.distance_km[
                    prev,
                    node,
                ]
            )

            if node != 0:

                served += 1

                # Waiting remains explicitly allowed.
                t = max(
                    t,
                    float(
                        eat[node - 1]
                    ),
                )

                tard = max(
                    0.0,
                    t
                    -
                    float(
                        lat[node - 1]
                    ),
                )

                total_tard += tard

                max_tard = max(
                    max_tard,
                    tard,
                )

                if tard > 1e-9:
                    late += 1

            prev = node

    ex = np.asarray(
        exposures,
        dtype=float,
    )

    return {
        "tardiness":
            float(total_tard),

        "distance":
            float(total_dist),

        "on_time":
            1.0
            -
            late
            /
            max(served, 1),

        "max_tardiness":
            float(max_tard),

        "omi_exposure_mean":
            float(ex.mean())
            if ex.size
            else 0.0,

        "omi_exposure_max":
            float(ex.max())
            if ex.size
            else 0.0,
    }


def evaluate_matched(
    routes,
    d,
    bank,
    coupling,
    impact_hawkes,
    alpha=0.95,
):

    rows = [
        simulate_matched(
            routes,
            d,
            scenario,
            bank,
            coupling,
            impact_hawkes,
        )
        for scenario
        in bank.scenarios
    ]

    tard = np.asarray(
        [
            r["tardiness"]
            for r in rows
        ],
        dtype=float,
    )

    on_time = np.asarray(
        [
            r["on_time"]
            for r in rows
        ],
        dtype=float,
    )

    max_tard = np.asarray(
        [
            r["max_tardiness"]
            for r in rows
        ],
        dtype=float,
    )

    exposure_mean = np.asarray(
        [
            r["omi_exposure_mean"]
            for r in rows
        ],
        dtype=float,
    )

    exposure_max = np.asarray(
        [
            r["omi_exposure_max"]
            for r in rows
        ],
        dtype=float,
    )

    var, cv = cvar(
        tard,
        alpha,
    )

    return {
        "tard_mean":
            float(tard.mean()),

        "tard_std":
            float(
                tard.std(ddof=1)
            )
            if len(tard) > 1
            else 0.0,

        "tard_var":
            float(var),

        "tard_cvar":
            float(cv),

        "on_time_mean":
            float(on_time.mean()),

        "max_tard_mean":
            float(
                max_tard.mean()
            ),

        "omi_exposure_mean":
            float(
                exposure_mean.mean()
            ),

        "omi_exposure_max":
            float(
                exposure_max.mean()
            ),

        "per_scenario_tardiness":
            tard.copy(),
    }
