"""
Derived tract-level measures.

Turns the raw ACS counts fetched in ``census_api.py`` into the rates and shares
used as covariates and outcomes. All shares are expressed in percentage points
(0-100). Denominators of zero are converted to ``NaN`` before division so that
empty universes propagate as missing rather than raising or producing spurious
infinities.
"""

import numpy as np
import pandas as pd


def derive_variables(df: pd.DataFrame, ethnic_group: str) -> pd.DataFrame:
    """Compute derived measures on the raw ACS panel for one study area.

    Parameters
    ----------
    df:
        Raw panel from :func:`intraethnic.census_api.fetch_all_acs`.
    ethnic_group:
        ``"Asian"`` or ``"Hispanic"``. Selects which population count becomes
        the co-ethnic numerator; any other value yields a missing co-ethnic
        share.

    Returns
    -------
    pandas.DataFrame
        Copy of ``df`` with the following added columns:
        ``pct_bachelors``, ``pct_renter``, ``pct_rent_burden``,
        ``pct_noncitizen``, ``coethnic_count`` and ``pct_coethnic``.
    """
    df = df.copy()

    df["bachelors_count"] = df["male_bachelors"] + df["female_bachelors"]
    df["pct_bachelors"] = (
        df["bachelors_count"] / df["edu_universe"].replace(0, np.nan) * 100
    )
    df["pct_renter"] = (
        df["renter_occ"] / df["total_occ"].replace(0, np.nan) * 100
    )

    burden_cols = [
        "rent_burden_30_34", "rent_burden_35_39",
        "rent_burden_40_49", "rent_burden_50plus",
    ]
    df["rent_burden_count"] = df[burden_cols].sum(axis=1)
    df["pct_rent_burden"] = (
        df["rent_burden_count"]
        / df["rent_burden_universe"].replace(0, np.nan) * 100
    )
    df["pct_noncitizen"] = (
        df["noncitizen_count"] / df["nativity_universe"].replace(0, np.nan) * 100
    )

    if ethnic_group == "Asian":
        df["coethnic_count"] = df["asian_alone"]
    elif ethnic_group == "Hispanic":
        df["coethnic_count"] = df["hispanic_any_race"]
    else:
        df["coethnic_count"] = np.nan

    df["pct_coethnic"] = (
        df["coethnic_count"] / df["total_pop"].replace(0, np.nan) * 100
    )
    return df
