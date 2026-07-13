#!/usr/bin/env python3
"""
Entry point for the intra-ethnic gentrification analysis.

Runs the full pipeline for all four study areas and writes the result tables to
``output/``. Configure logging verbosity here; all analysis logic lives in the
``intraethnic`` package.

Usage
-----
    export CENSUS_API_KEY=your_key_here   # optional but recommended
    python run_analysis.py
"""

import logging
import warnings

from intraethnic.pipeline import run_analysis

# ACS variables occasionally contain sentinel/negative values that trigger
# benign RuntimeWarnings during division; silence them for a clean run log.
warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format="%(message)s")


if __name__ == "__main__":
    run_analysis()
