# Built by Us, Displaced by Us: Evidence of Intra-ethnic Gentrification from New York City Redevelopments

Replication code for a tract-level, entropy-balanced Difference-in-Differences
(DiD) study of how neighborhood redevelopment and rezoning affect rents, renter
share, and the non-citizen population share in four New York City immigrant
neighborhoods. The pipeline downloads American Community Survey (ACS) data
directly from the Census API, builds the analytic panel, estimates weighted DiD
treatment effects, and runs pre-treatment parallel-trends diagnostics.

## Research design

Each study area pairs a redevelopment/rezoning **treatment** corridor against
nearby **control** tracts in the same borough. The co-ethnic population used to
measure displacement is the group associated with each neighborhood.

| Area | Borough (county) | Co-ethnic group | Treatment year | Treated / control tracts |
|------|------------------|-----------------|:--------------:|:------------------------:|
| Flushing | Queens (081) | Asian | 2018 | 4 / 5 |
| Washington Heights | New York (061) | Hispanic | 2018 | 12 / 8 |
| Sunset Park | Kings (047) | Asian | 2018 | 7 / 6 |
| Jackson Heights | Queens (081) | Hispanic | 2019 | 6 / 5 |

- **Panel.** ACS 5-year estimates at four vintages — **2009, 2014, 2019, 2023**
  (the end years of the 5-year windows) — giving two pre- and two
  post-treatment observations per area.
- **Covariates balanced (pre-treatment).** Median household income and renter
  share.
- **Outcomes.** Median gross rent, renter share, and non-citizen share.
- **Estimator.** Entropy balancing reweights control tracts so their weighted
  pre-treatment covariate means match the treated means; the weights then feed a
  weighted DiD average treatment effect on the treated (ATT). Inference is a
  5,000-replicate nonparametric bootstrap.
- **Diagnostic.** A pre-treatment `treated × post` interaction test for
  differential trends.

The exact tract lists, treatment years, and ACS variable codes are all declared
in [`intraethnic/config.py`](intraethnic/config.py).

## Repository layout

```
.
├── run_analysis.py            # entry point: runs all areas, writes output/
├── requirements.txt
├── intraethnic/               # analysis package
│   ├── __init__.py
│   ├── config.py              # study areas, tract lists, ACS vars, seeds
│   ├── census_api.py          # ACS 5-year API client + panel assembly
│   ├── variables.py           # derived rates and shares
│   ├── matching.py            # entropy balancing + balance diagnostics
│   ├── did.py                 # weighted DiD ATT + bootstrap
│   ├── diagnostics.py         # parallel-trends test
│   └── pipeline.py            # orchestration + output writing
└── output/                    # result tables (created on run)
```

Each module has a header docstring explaining its role and the assumptions
behind it; `config.py` is the single place to change the research design.

## Requirements

- **Python 3.10 or newer** (the code uses `X | None` type hints).
- Packages in [`requirements.txt`](requirements.txt): `numpy`, `pandas`,
  `scipy`, `statsmodels`, `requests`.

## Setup

```bash
# 1. (recommended) create a virtual environment
python3 -m venv .venv && source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. get a free Census API key and export it
#    https://api.census.gov/data/key_signup.html
export CENSUS_API_KEY=your_key_here
```

The Census API accepts a limited number of unauthenticated requests, so the
pipeline still runs without a key — just more slowly and with a chance of rate
limiting. A key is strongly recommended.

## Running the analysis

```bash
python run_analysis.py
```

The script logs each area's progress through five stages (fetch → derive →
match → estimate → diagnose) and writes four CSVs to `output/`:

| File | Contents |
|------|----------|
| `did_results.csv` | Weighted DiD ATT per area × outcome × post-year, with bootstrap SE, 95% CI, p-value, and significance stars. |
| `parallel_trends.csv` | Pre-treatment `treated × post` interaction coefficient, p-value, and verdict per area × outcome. |
| `matching_balance_revised.csv` | Post-balancing weighted standardized mean differences (SMD) per covariate. |
| `matching_weights_revised.csv` | Entropy-balancing weight assigned to each tract. |

Runtime is dominated by the Census API calls (8 requests per area) and the
bootstrap; a full run typically finishes in a few minutes.

## Reproducibility

- **Determinism.** All randomness comes from a single NumPy generator seeded
  with `RANDOM_SEED = 42` in `config.py`. Because the areas, outcomes, and years
  are iterated in a fixed order, repeated runs are bit-for-bit identical.
- **Data provenance.** Data is pulled live from the Census ACS 5-year detailed
  tables. Results are keyed to the ACS 2020-vintage census-tract boundaries; if
  the Bureau redraws tracts, the tract lists in `config.py` must be revisited.
  The per-vintage tract-coverage report printed during a run flags any
  configured tract the API did not return.
- **Interpreting balance.** An SMD below 0.10 indicates good covariate balance;
  the pipeline warns when any covariate exceeds 0.25 after balancing.
- **Knobs.** Bootstrap replications (`N_BOOTSTRAP`), the seed, the covariate and
  outcome lists, and the study areas are all set at the top of `config.py`.

## How the pieces fit together

`run_analysis.py` → `pipeline.run_analysis()` loops over `config.STUDY_AREAS`
and, for each area, calls `pipeline.run_area()`, which chains:
`census_api.fetch_all_acs` → `variables.derive_variables` →
`matching.entropy_balance_match` → `did.did_att` (per outcome/post-year) →
`diagnostics.parallel_trends_test`. The per-area tables are concatenated and
written to `output/`.

## Citation

> Cheng, A. *Built by Us, Displaced by Us: Evidence of Intra-ethnic
> Gentrification from New York City Redevelopments.* Working paper.

## Data source

U.S. Census Bureau, American Community Survey 5-Year Estimates (2005–2009,
2010–2014, 2015–2019, 2019–2023), accessed via the Census Data API. ACS data are
in the public domain; see the Census Bureau's terms of service for the API.
