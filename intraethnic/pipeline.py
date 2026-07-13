"""
End-to-end analysis pipeline.

Ties the modules together: for each study area it fetches the ACS panel, derives
measures, solves for entropy-balancing weights on the pre-treatment covariates,
estimates the weighted DiD ATT for every post-period/outcome pair, and runs the
parallel-trends diagnostic. ``run_analysis`` loops over all areas and writes the
four combined output tables to ``output/``.

Run it via the ``run_analysis.py`` entry point at the repository root.
"""

import logging
import os

import pandas as pd

from .census_api import fetch_all_acs
from .config import ACS_VINTAGES, MATCHING_VARS, OUTCOME_VARS, STUDY_AREAS
from .diagnostics import parallel_trends_test
from .did import did_att
from .matching import entropy_balance_match
from .variables import derive_variables

log = logging.getLogger(__name__)

# Output tables written by run_analysis(), relative to OUTPUT_DIR.
OUTPUT_DIR = "output"
OUTPUT_FILES = {
    "did": "did_results.csv",
    "trends": "parallel_trends.csv",
    "balance": "matching_balance_revised.csv",
    "weights": "matching_weights_revised.csv",
}


def run_area(area_name: str, cfg: dict) -> dict:
    """Run the full estimation pipeline for a single study area.

    Returns a dict of DataFrames (``did``, ``trends``, ``balance``, ``weights``)
    plus the matched tract-ID lists, or an empty dict if no ACS data was found
    for the configured tracts.
    """
    log.info("\n%s\nSTUDY AREA: %s\n%s", "=" * 60, area_name.upper(), "=" * 60)

    state, county = cfg["state"], cfg["county"]
    treatment_ids = [state + county + t for t in cfg["treatment_tracts"]]
    control_ids   = [state + county + c for c in cfg["control_tracts"]]
    ethnic_group  = cfg["ethnic_group"]
    tx_year       = cfg["treatment_year"]

    # [1/5] Pull the raw multi-vintage ACS panel for the county.
    log.info("\n[1/5] Fetching ACS data...")
    df_raw = fetch_all_acs(state, county)

    # [2/5] Build derived rates/shares.
    log.info("[2/5] Deriving variables...")
    df = derive_variables(df_raw, ethnic_group)

    all_study_ids = treatment_ids + control_ids
    df_study = df[df.index.isin(all_study_ids)].copy()

    if df_study.empty:
        log.warning(
            "  WARNING: No data found for specified tracts. "
            "Check tract IDs against current Census boundary vintages."
        )
        return {}

    # Report how many of the configured tracts were actually found per vintage.
    log.info("\n  Tract coverage by ACS vintage:")
    for yr in ACS_VINTAGES:
        have = set(df_study.loc[df_study["year"] == yr].index)
        missing = [tract_id for tract_id in all_study_ids if tract_id not in have]
        log.info("    %d: %d/%d tracts found%s",
                 yr, len(have), len(all_study_ids),
                 f" ({len(missing)} missing)" if missing else "")

    # [3/5] Solve for entropy-balancing weights on the last pre-treatment vintage.
    log.info("\n[3/5] Running entropy-balanced matching...")
    pre_years_all = [y for y in ACS_VINTAGES if y < tx_year]
    match_year = max(pre_years_all)
    df_pre = df_study[df_study["year"] == match_year]

    matched_df, matched_ids, match_weights, balance_df = entropy_balance_match(
        df_pre, treatment_ids, control_ids, MATCHING_VARS
    )

    matched_treat = [i for i in matched_ids if i in treatment_ids]
    matched_ctrl  = [i for i in matched_ids if i in control_ids]
    log.info(
        "  Matched: %d treatment, %d control tracts",
        len(matched_treat), len(matched_ctrl),
    )

    # [4/5] Weighted DiD ATT for each post-period x outcome.
    log.info("\n[4/5] Estimating DiD ATT...")
    post_years = [y for y in ACS_VINTAGES if y >= tx_year]

    did_results = []
    for post_yr in post_years:
        for outcome in OUTCOME_VARS:
            result = did_att(
                df_study, matched_ids, matched_treat,
                match_year, post_yr, outcome, weights=match_weights,
            )
            result["area"] = area_name
            result["match_method"] = "entropy_balancing"
            did_results.append(result)

    did_df = pd.DataFrame(did_results)
    log.info(
        "\n  DiD Results (pre=%d):\n%s", match_year,
        did_df[["outcome", "post_year", "ATT", "SE", "CI_lo", "CI_hi",
                "p_value", "sig"]].to_string(index=False),
    )

    # [5/5] Pre-treatment parallel-trends diagnostic per outcome.
    log.info("\n[5/5] Testing parallel pre-trends...")
    trends_results = []
    for outcome in OUTCOME_VARS:
        res = parallel_trends_test(
            df_study, matched_ids, matched_treat, pre_years_all, outcome,
        )
        res["area"] = area_name
        trends_results.append(res)
        log.info(
            "  %s: coef=%.4f, p=%.4f -> %s",
            outcome,
            res["interaction_coef"] if not pd.isna(res["interaction_coef"]) else float("nan"),
            res["p_value"] if not pd.isna(res["p_value"]) else float("nan"),
            res["conclusion"],
        )

    return {
        "did": did_df,
        "trends": pd.DataFrame(trends_results),
        "matched_ids": matched_ids,
        "matched_treat": matched_treat,
        "matched_ctrl": matched_ctrl,
        "balance": balance_df.assign(area=area_name, match_method="entropy_balancing"),
        "weights": (
            match_weights.rename("weight")
            .reset_index()
            .rename(columns={"index": "GEOID"})
            .assign(area=area_name, treated=lambda d: d["GEOID"].isin(matched_treat).astype(int))
        ),
    }


def run_analysis(out_dir: str = OUTPUT_DIR) -> None:
    """Run every study area and write the combined result tables to ``out_dir``.

    Produces four CSVs — DiD results, parallel-trends tests, matching balance,
    and matching weights — pooled across all areas.
    """
    all_did = []
    all_trends = []
    all_balance = []
    all_weights = []

    for area_name, cfg in STUDY_AREAS.items():
        results = run_area(area_name, cfg)
        if results:
            all_did.append(results["did"])
            all_trends.append(results["trends"])
            all_balance.append(results["balance"])
            all_weights.append(results["weights"])

    if not all_did:
        log.error("No results produced. Check CENSUS_API_KEY and tract IDs.")
        return

    did_combined     = pd.concat(all_did, ignore_index=True)
    trends_combined  = pd.concat(all_trends, ignore_index=True)
    balance_combined = pd.concat(all_balance, ignore_index=True)
    weights_combined = pd.concat(all_weights, ignore_index=True)

    os.makedirs(out_dir, exist_ok=True)
    did_path     = os.path.join(out_dir, OUTPUT_FILES["did"])
    trends_path  = os.path.join(out_dir, OUTPUT_FILES["trends"])
    balance_path = os.path.join(out_dir, OUTPUT_FILES["balance"])
    weights_path = os.path.join(out_dir, OUTPUT_FILES["weights"])
    did_combined.to_csv(did_path, index=False)
    trends_combined.to_csv(trends_path, index=False)
    balance_combined.to_csv(balance_path, index=False)
    weights_combined.to_csv(weights_path, index=False)

    log.info(
        "\n%s\nOUTPUTS SAVED\n  DiD results     -> %s\n  Parallel trends -> %s"
        "\n  Match balance   -> %s\n  Match weights   -> %s\n%s",
        "=" * 60, did_path, trends_path, balance_path, weights_path, "=" * 60,
    )
