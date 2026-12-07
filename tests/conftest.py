"""Fixtures/conftest of the inference package tests.

The package tests are SELF-CONTAINED: they run with numpy only (infer_venv, 3.12). The gates that
compare against lib/preprocessing (bit-exact encoding) import lib+pandas behind a guard -> skip
when absent, so the property-based ring stays green everywhere.
"""
import os
import sys
from pathlib import Path

# BLAS=1 early in the process (before numpy): bit-exact determinism, like the repo's tests/conftest.py.
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

_INFER_DIR = Path(__file__).resolve().parent.parent      # package root
_REPO_ROOT = _INFER_DIR                                   # repository root (for lib/, gates only)
for _p in (str(_INFER_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
