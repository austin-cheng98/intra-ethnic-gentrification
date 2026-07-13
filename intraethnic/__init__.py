"""
Intra-ethnic gentrification analysis package.

"Built by Us, Displaced by Us: Evidence of Intra-ethnic Gentrification from New
York City Redevelopments."

Estimates the effect of neighborhood redevelopment/rezoning on rents, renter
share, and non-citizen share across four New York City immigrant neighborhoods,
using entropy-balanced, tract-level Difference-in-Differences on U.S. Census ACS
5-year data.

Modules
-------
config       Study areas, tract lists, ACS variables, seeds and constants.
census_api   ACS 5-year API client and panel assembly.
variables    Derived tract-level rates and shares.
matching     Entropy-balancing weights and covariate-balance diagnostics.
did          Weighted DiD ATT estimator with a nonparametric bootstrap.
diagnostics  Pre-treatment parallel-trends test.
pipeline     Orchestration and output writing.

Typical use::

    from intraethnic.pipeline import run_analysis
    run_analysis()
"""

from .pipeline import run_analysis, run_area

__all__ = ["run_analysis", "run_area"]

__version__ = "1.0.0"
