"""
U.S. Census Bureau ACS 5-year API client.

Thin, retrying wrappers around the ACS 5-year detailed-tables endpoint that pull
tract-level data for a given state/county and assemble the multi-vintage panel.
No transformation of the data happens here beyond type coercion and building the
11-digit ``GEOID`` (state + county + tract); derived measures live in
``variables.py``.
"""

import logging
import time

import pandas as pd
import requests

from .config import ACS_VARS_BASE, ACS_VARS_RACE, ACS_VINTAGES, CENSUS_API_KEY

log = logging.getLogger(__name__)


def census_get(url: str, params: dict, retries: int = 3) -> list:
    """GET a Census API URL with exponential backoff, returning parsed JSON.

    The API key is dropped from the request when it is missing or left at the
    ``YOUR_KEY_HERE`` placeholder, so keyless (rate-limited) runs still work. A
    non-JSON body (usually an HTML error page) is surfaced with a short preview
    to make transient API failures easy to diagnose.
    """
    params = params.copy()
    if not CENSUS_API_KEY or CENSUS_API_KEY == "YOUR_KEY_HERE":
        params.pop("key", None)

    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            try:
                return r.json()
            except ValueError as e:
                preview = r.text[:250].replace("\n", " ")
                raise ValueError(
                    f"Census API returned non-JSON response from {r.url}: {preview}"
                ) from e
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def fetch_acs5(year: int, variables: dict, state: str, county: str) -> pd.DataFrame:
    """Fetch one ACS 5-year vintage for all tracts in a county.

    Returns a DataFrame indexed by 11-digit ``GEOID`` with the requested
    variables renamed to their readable column names and coerced to numeric,
    plus a ``year`` column.
    """
    base = f"https://api.census.gov/data/{year}/acs/acs5"
    params = {
        "get": "NAME," + ",".join(variables.keys()),
        "for": "tract:*",
        "in": f"state:{state} county:{county}",
        "key": CENSUS_API_KEY,
    }
    raw = census_get(base, params)
    df = pd.DataFrame(raw[1:], columns=raw[0])
    df["GEOID"] = df["state"] + df["county"] + df["tract"]
    df = df.set_index("GEOID").rename(columns=variables)
    for col in variables.values():
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["year"] = year
    return df[list(variables.values()) + ["year"]]


def fetch_all_acs(state: str, county: str) -> pd.DataFrame:
    """Build the stacked multi-vintage panel for one county.

    For each vintage in ``ACS_VINTAGES`` the base and race/ethnicity variable
    sets are fetched and joined, then the vintages are concatenated into one
    long (tract x year) frame.
    """
    frames = []
    for yr in ACS_VINTAGES:
        log.info("  Fetching ACS %d for county %s...", yr, county)
        df_base = fetch_acs5(yr, ACS_VARS_BASE, state, county)
        df_race = fetch_acs5(yr, ACS_VARS_RACE, state, county)
        df = df_base.join(df_race, rsuffix="_r")
        df["year"] = yr
        frames.append(df)
    return pd.concat(frames)
