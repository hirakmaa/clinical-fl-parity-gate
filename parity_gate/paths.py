"""Default locations. Each can be overridden with an environment variable."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CSV_DIR = os.environ.get("FL_CSV_DIR", os.path.join(REPO, "results_v2", "csv"))
OUTPUTS = os.path.join(HERE, "outputs")
RUNS = os.environ.get("FL_OUT", os.path.join(HERE, "runs"))
BRFSS_CSV = os.environ.get("BRFSS_CSV", os.path.join(REPO, "data", "cdc_diabetes_health_indicators.csv"))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
