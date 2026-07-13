"""
Entropy-balancing weights and covariate-balance diagnostics.

Rather than discarding control tracts (as nearest-neighbor matching would), this
module reweights them so that the *weighted* control means of the pre-treatment
covariates equal the treated means. The weights are then carried into the
weighted DiD estimator in ``did.py``. Balance is summarized with the
standardized mean difference (SMD); an SMD below 0.10 is conventionally read as
good balance and 0.25 as the outer bound of acceptable balance.
"""

import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize

log = logging.getLogger(__name__)


def weighted_smd_table(
    df: pd.DataFrame,
    match_vars: list,
    treatment_col: str = "treated",
    weights: pd.Series | None = None,
) -> pd.DataFrame:
    """Standardized mean differences between treated and (weighted) control tracts.

    The SMD is the absolute difference in means divided by the pooled standard
    deviation. When ``weights`` are supplied the control mean is the
    weight-weighted average, so this doubles as the post-balancing diagnostic.
    """
    rows = []
    treated = df[df[treatment_col] == 1]
    controls = df[df[treatment_col] == 0]
    for var in match_vars:
        t_vals = treated[var].dropna()
        c_vals = controls[var].dropna()
        if t_vals.empty or c_vals.empty:
            rows.append({"variable": var, "SMD": np.nan})
            continue

        if weights is not None:
            c_w = weights.reindex(c_vals.index).fillna(0.0)
            c_mean = np.average(c_vals, weights=c_w) if c_w.sum() else np.nan
        else:
            c_mean = c_vals.mean()

        pooled_sd = np.sqrt((t_vals.var(ddof=0) + c_vals.var(ddof=0)) / 2)
        smd = abs(t_vals.mean() - c_mean) / pooled_sd if pooled_sd else np.nan
        rows.append({
            "variable": var,
            "treated_mean": round(t_vals.mean(), 3),
            "control_mean": round(c_mean, 3) if not np.isnan(c_mean) else np.nan,
            "SMD": round(smd, 3) if not np.isnan(smd) else np.nan,
        })
    return pd.DataFrame(rows)


def entropy_balance_match(
    df_pre: pd.DataFrame,
    treatment_ids: list,
    control_ids: list,
    match_vars: list,
) -> tuple[pd.DataFrame, list, pd.Series, pd.DataFrame]:
    """Solve for control weights that balance pre-treatment covariate means.

    The optimizer (SLSQP) minimizes the squared, scale-normalized distance
    between the weighted control means and the treated means, subject to the
    weights being non-negative and summing to one. A small ridge penalty
    (``0.001``) toward uniform weights keeps the solution from collapsing onto a
    few controls. Treated tracts always carry unit weight; control weights are
    rescaled to sum to the number of treated tracts so the two groups are
    comparably weighted in the DiD.

    If the optimizer fails to converge the sample falls back to unweighted
    (uniform) weights and a warning is logged.

    Returns
    -------
    (matched_df, matched_ids, weights, balance_table)
        ``weights`` is indexed by ``GEOID`` (treated + control); ``balance_table``
        is the post-balancing weighted SMD table.
    """
    all_ids = treatment_ids + control_ids
    df = df_pre.loc[df_pre.index.isin(all_ids), match_vars].copy()
    df["treated"] = df.index.isin(treatment_ids).astype(int)
    df = df.dropna(subset=match_vars)

    treated = df[df["treated"] == 1]
    controls = df[df["treated"] == 0]
    if treated.empty or controls.empty:
        return df.iloc[0:0].copy(), [], pd.Series(dtype=float), pd.DataFrame()

    x_control = controls[match_vars].to_numpy(dtype=float)
    target = treated[match_vars].mean().to_numpy(dtype=float)
    scale = df[match_vars].std(ddof=0).replace(0, 1).to_numpy(dtype=float)
    n_control = len(controls)
    initial = np.ones(n_control) / n_control

    def objective(w):
        weighted_mean = w @ x_control
        imbalance = ((weighted_mean - target) / scale) ** 2
        regularization = 0.001 * np.sum((w - initial) ** 2)
        return float(np.sum(imbalance) + regularization)

    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0, 1)] * n_control,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1},
        options={"maxiter": 1000, "ftol": 1e-10},
    )
    if not result.success:
        log.warning("  Entropy balancing failed; falling back to unweighted sample.")
        weights = pd.Series(1.0, index=df.index, dtype=float)
    else:
        weights = pd.Series(1.0, index=df.index, dtype=float)
        weights.loc[controls.index] = result.x * len(treated)

    balance = weighted_smd_table(df, match_vars, weights=weights)
    log.info("\n  Entropy-balanced Balance (weighted SMD):\n%s",
             balance.to_string(index=False))
    poorly_balanced = balance[balance["SMD"] >= 0.25]
    if not poorly_balanced.empty:
        log.warning("  WARNING: SMD >= 0.25 for: %s",
                    poorly_balanced["variable"].tolist())

    return df, df.index.tolist(), weights, balance
