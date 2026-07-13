"""
Weighted Difference-in-Differences estimator with a bootstrap.

Estimates the average treatment effect on the treated (ATT) as the difference
between the treated group's mean pre-to-post change and the entropy-weighted
control group's mean change. Standard errors, confidence intervals and p-values
come from a nonparametric bootstrap that resamples treated and control tracts
independently.

Determinism: the bootstrap draws from the single shared ``rng`` defined in
``config.py``. Given the seed and the fixed iteration order in ``pipeline.py``,
results are reproducible to the last digit.
"""

import numpy as np
import pandas as pd
from scipy import stats

from .config import N_BOOTSTRAP, rng


def _empty_result(outcome: str, pre_year: int, post_year: int, note: str) -> dict:
    """Placeholder row returned when an ATT cannot be estimated."""
    return {
        "outcome": outcome,
        "pre_year": pre_year,
        "post_year": post_year,
        "ATT": np.nan,
        "SE": np.nan,
        "CI_lo": np.nan,
        "CI_hi": np.nan,
        "p_value": np.nan,
        "sig": "",
        "note": note,
    }


def did_att(
    df_long: pd.DataFrame,
    matched_ids: list,
    treatment_ids: list,
    pre_year: int,
    post_year: int,
    outcome: str,
    weights: pd.Series | None = None,
) -> dict:
    """Estimate the weighted DiD ATT for one outcome and one post-period.

    The point estimate is ``mean(delta_treated) - weighted_mean(delta_control)``
    where ``delta`` is the tract-level change in ``outcome`` from ``pre_year`` to
    ``post_year``. Only tracts observed in both periods contribute. Inference is
    a ``N_BOOTSTRAP``-replicate resampling of treated and control tracts; the SE
    is the bootstrap standard deviation, the CI the 2.5/97.5 percentiles, and the
    p-value a normal approximation on ``ATT / SE``.

    Returns a result dict; on any degenerate case (no common tracts, all-missing
    outcome) it returns an :func:`_empty_result` row with an explanatory note.
    """
    control_ids = [i for i in matched_ids if i not in treatment_ids]
    if not treatment_ids or not control_ids:
        return _empty_result(
            outcome, pre_year, post_year,
            "Insufficient matched treatment/control tracts",
        )

    df_pre = df_long[df_long["year"] == pre_year]
    df_post = df_long[df_long["year"] == post_year]
    common_ids = [
        tract_id for tract_id in matched_ids
        if tract_id in df_pre.index and tract_id in df_post.index
    ]
    common_treat = [tract_id for tract_id in common_ids if tract_id in treatment_ids]
    common_ctrl = [tract_id for tract_id in common_ids if tract_id not in treatment_ids]

    if not common_treat or not common_ctrl:
        return _empty_result(
            outcome, pre_year, post_year,
            "No common pre/post matched treatment/control tracts",
        )

    pre_vals = df_pre.loc[common_ids, outcome]
    post_vals = df_post.loc[common_ids, outcome]
    delta = (post_vals - pre_vals).dropna()
    common_treat = [tract_id for tract_id in common_treat if tract_id in delta.index]
    common_ctrl = [tract_id for tract_id in common_ctrl if tract_id in delta.index]

    if not common_treat or not common_ctrl:
        return _empty_result(
            outcome, pre_year, post_year, "Insufficient common outcome data",
        )

    if weights is None:
        weights = pd.Series(1.0, index=common_ids, dtype=float)

    def _control_mean(ids):
        vals = delta.loc[ids].dropna()
        w = weights.reindex(vals.index).fillna(1.0)
        return np.average(vals, weights=w) if len(vals) and w.sum() else np.nan

    def _att(tids, cids):
        return delta.loc[tids].mean() - _control_mean(cids)

    point_est = _att(common_treat, common_ctrl)
    if np.isnan(point_est):
        return _empty_result(
            outcome, pre_year, post_year, "Insufficient common outcome data",
        )

    boot_ests = [
        _att(
            rng.choice(common_treat, size=len(common_treat), replace=True).tolist(),
            rng.choice(common_ctrl, size=len(common_ctrl), replace=True).tolist(),
        )
        for _ in range(N_BOOTSTRAP)
    ]

    boot_arr = np.array(boot_ests)
    se = np.nanstd(boot_arr)
    ci_lo, ci_hi = np.nanpercentile(boot_arr, [2.5, 97.5])
    z = point_est / (se + 1e-9)
    p_val = 2 * (1 - stats.norm.cdf(abs(z)))

    return {
        "outcome": outcome,
        "pre_year": pre_year,
        "post_year": post_year,
        "ATT": round(point_est, 3),
        "SE": round(se, 3),
        "CI_lo": round(ci_lo, 3),
        "CI_hi": round(ci_hi, 3),
        "p_value": round(p_val, 4),
        "sig": (
            "***" if p_val < 0.01 else
            "**"  if p_val < 0.05 else
            "*"   if p_val < 0.10 else ""
        ),
    }
