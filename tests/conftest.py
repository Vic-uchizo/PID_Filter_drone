import os
import sys

import matplotlib

# Headless backend for all tests (no GUI windows).
matplotlib.use("Agg")

# Ensure project root is importable when running `python -m pytest` from repo root.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
