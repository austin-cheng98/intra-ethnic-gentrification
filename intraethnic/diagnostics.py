"""
Pre-treatment parallel-trends diagnostics.

The DiD identifying assumption is that, absent treatment, treated and control
tracts would have followed parallel paths. This module tests that assumption on
the *pre-treatment* vintages by regressing the outcome on a treated x post
interaction restricted to the pre-period; a coefficient that is statistically
indistinguishable from zero (p >= 0.10) is consistent with parallel trends.
"""

import numpy as np
import pandas as pd


def parallel_trends_test(
    df_long: pd.DataFrame,
    matched_ids: list,
    treatment_ids: list,
    pre_years: list,
    outcome: str,
) -> dict:
    """Test for differential pre-trends between treated and control tracts.

    Fits ``outcome ~ treated * post_pre`` on the pre-treatment vintages only,
    where ``post_pre`` splits the pre-period at its earliest year. The
    interaction coefficient captures any divergence in trend before treatment.

    Returns a dict with the interaction coefficient, its p-value, and a plain
    conclusion. Requires at least 10 non-missing tract-year observations;
    otherwise it returns an "Insufficient data" result.
    """
    from statsmodels.formula.api import ols

    df_pre = df_long[
        df_long.index.isin(matched_ids) & df_long["year"].isin(pre_years)
    ][[outcome, "year"]].copy()
    df_pre["treated"] = df_pre.index.isin(treatment_ids).astype(int)
    df_pre["post_pre"] = (df_pre["year"] > min(pre_years)).astype(int)
    df_pre = df_pre.dropna(subset=[outcome])

    if len(df_pre) < 10:
        return {
            "outcome": outcome,
            "interaction_coef": np.nan,
            "p_value": np.nan,
            "conclusion": "Insufficient data",
        }

    try:
        model = ols(f"{outcome} ~ treated * post_pre", data=df_pre).fit()
        coef = model.params.get("treated:post_pre", np.nan)
        pval = model.pvalues.get("treated:post_pre", np.nan)
        conclusion = (
            "Parallel trends supported (p >= 0.10)"
            if pval >= 0.10
            else "WARNING: Parallel trends may be violated (p < 0.10)"
        )
    except Exception as e:
        coef, pval, conclusion = np.nan, np.nan, f"Error: {e}"

    return {
        "outcome": outcome,
        "interaction_coef": round(coef, 4) if not np.isnan(coef) else np.nan,
        "p_value": round(pval, 4) if not np.isnan(pval) else np.nan,
        "conclusion": conclusion,
    }
