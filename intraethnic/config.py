"""
Study configuration and constants.

Everything that defines *what* is estimated — the study areas, the treatment and
control census tracts, the treatment years, the ACS variables pulled from the
Census API, the matching covariates, and the outcomes — lives here so that the
analysis code in the other modules stays generic and the research design is
auditable in a single place.

Reproducibility notes
----------------------
* ``ACS_VINTAGES`` are the *end years* of the ACS 5-year windows. 2014, for
  example, is the 2010-2014 5-year estimate. These four vintages give two
  pre-treatment and two post-treatment observations for every study area.
* ``RANDOM_SEED`` seeds a single module-level NumPy ``Generator`` (``rng``) that
  is shared by the bootstrap in ``did.py``. Because every random draw in the
  pipeline comes from this one generator and the areas/outcomes/years are
  iterated in a fixed order, a full run is bit-for-bit reproducible.
* Tract IDs are 6-digit census-tract codes within the listed state/county FIPS.
  They are keyed to the ACS 2020-vintage tract boundaries; if the Census Bureau
  re-draws boundaries these lists must be revisited.
"""

import os

import numpy as np

# ---------------------------------------------------------------------------
# API credentials
# ---------------------------------------------------------------------------
# A free Census API key (https://api.census.gov/data/key_signup.html) should be
# exported as CENSUS_API_KEY. The Census API tolerates keyless requests at a low
# rate limit, so the pipeline still runs (more slowly) if this is unset.
CENSUS_API_KEY = os.environ.get("CENSUS_API_KEY")

# ---------------------------------------------------------------------------
# Panel structure
# ---------------------------------------------------------------------------
# End years of the ACS 5-year estimates used to build the tract-level panel.
ACS_VINTAGES = [2009, 2014, 2019, 2023]

# ---------------------------------------------------------------------------
# Inference settings
# ---------------------------------------------------------------------------
N_BOOTSTRAP = 5000
RANDOM_SEED = 42

# Single shared generator. Import this object (not a fresh Generator) wherever
# randomness is needed so that the whole run is deterministic given the seed.
rng = np.random.default_rng(RANDOM_SEED)

# ---------------------------------------------------------------------------
# Covariates and outcomes
# ---------------------------------------------------------------------------
# Pre-treatment covariates balanced across treatment and control tracts.
MATCHING_VARS = [
    "median_hh_income",
    "pct_renter",
]

# Post-treatment outcomes on which the DiD ATT is estimated.
OUTCOME_VARS = [
    "median_gross_rent",
    "pct_renter",
    "pct_noncitizen",
]

# ---------------------------------------------------------------------------
# Study areas
# ---------------------------------------------------------------------------
# Four New York City immigrant neighborhoods, each pairing a redevelopment /
# rezoning "treatment" corridor against nearby untreated "control" tracts of the
# same borough. ``ethnic_group`` selects which co-ethnic population share is
# derived for that area (see variables.py). ``treatment_year`` is the first ACS
# vintage treated as "post".
STUDY_AREAS = {
    "flushing": {
        "state": "36",
        "county": "081",
        "treatment_tracts": [
            "084500", "084900", "085300", "085500",
        ],
        "control_tracts": [
            "085700", "085900", "086100", "086300", "086500",
        ],
        "treatment_year": 2018,
        "ethnic_group": "Asian",
    },
    "washington_heights": {
        "state": "36",
        "county": "061",
        "treatment_tracts": [
            "023900", "024100", "024301", "024500",
            "024700", "024900", "025100", "025300",
            "025500", "026100", "026300", "026500",
        ],
        "control_tracts": [
            "026700", "027300", "027500", "028100",
            "028300", "028700", "028900", "029500",
        ],
        "treatment_year": 2018,
        "ethnic_group": "Hispanic",
    },
    "sunset_park": {
        "state": "36",
        "county": "047",
        "treatment_tracts": [
            "007000",  # 8th Ave corridor, 42nd-46th St core
            "007200",  # 8th Ave corridor, 46th-52nd St core
            "007400",  # 8th Ave corridor, 52nd-58th St core
            "007600",  # 8th Ave corridor, 58th-65th St core
            "001800",  # Brooklyn Army Terminal / NYCEDC waterfront
            "002000",  # MADE Bush Terminal / NYCEDC waterfront
            "002200",  # South Brooklyn Marine Terminal zone
        ],
        "control_tracts": [
            "012200",  # East Sunset Park residential (east of 6th Ave)
            "012400",  # East Sunset Park residential
            "012600",  # East Sunset Park residential
            "012800",  # East Sunset Park / Borough Park fringe
            "013000",  # Borough Park fringe, outside intervention zone
            "013200",  # Borough Park fringe, outside intervention zone
        ],
        "treatment_year": 2018,
        "ethnic_group": "Asian",
    },
    "jackson_heights": {
        "state": "36",
        "county": "081",
        "treatment_tracts": [
            "027300",  # Roosevelt Ave core, 74th-82nd St (Little Colombia)
            "027500",  # Roosevelt Ave / 37th Ave, 82nd-90th St corridor
            "027700",  # 37th Ave commercial core, historic district zone
            "027900",  # Roosevelt Ave, 74th St subway hub / Little India
            "028100",  # 37th Ave south -- Colombian/Ecuadorian residential
            "028300",  # Junction Blvd -- South American residential core
        ],
        "control_tracts": [
            "028500",  # Northern Jackson Heights / Elmhurst fringe
            "028700",  # Elmhurst -- outside BID and Open Streets footprint
            "028900",  # Elmhurst residential, outside intervention zone
            "029100",  # Corona fringe, outside primary treatment corridor
            "029300",  # Corona residential, outside Roosevelt Ave BID
        ],
        "treatment_year": 2019,
        "ethnic_group": "Hispanic",
    },
}

# ---------------------------------------------------------------------------
# ACS variable dictionaries
# ---------------------------------------------------------------------------
# Maps raw ACS detailed-table codes to the readable column names used
# throughout the pipeline. Split into a "base" set (fetched for every area) and
# a "race/ethnicity" set (used to build the co-ethnic population share).
ACS_VARS_BASE = {
    "B19013_001E": "median_hh_income",
    "B15002_015E": "male_bachelors",
    "B15002_032E": "female_bachelors",
    "B15002_001E": "edu_universe",
    "B25003_003E": "renter_occ",
    "B25003_001E": "total_occ",
    "B25064_001E": "median_gross_rent",
    "B25070_007E": "rent_burden_30_34",
    "B25070_008E": "rent_burden_35_39",
    "B25070_009E": "rent_burden_40_49",
    "B25070_010E": "rent_burden_50plus",
    "B25070_001E": "rent_burden_universe",
    "B05001_006E": "noncitizen_count",
    "B05001_001E": "nativity_universe",
}

ACS_VARS_RACE = {
    "B02001_005E": "asian_alone",
    "B03003_003E": "hispanic_any_race",
    "B01003_001E": "total_pop",
}
