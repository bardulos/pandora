"""Fixture/conftest dei test del pacchetto inference/.

I test del pacchetto sono AUTOCONTENUTI: girano con solo numpy (infer_venv, 3.12). I gate che
confrontano con lib/preprocessing (bit-exact encoding) importano lib+pandas con guard -> skip
quando assenti, cosi' l'anello property-based resta verde ovunque.
"""
import os
import sys
from pathlib import Path

# BLAS=1 process-early (prima di numpy): determinismo bit-exact, come tests/conftest.py del repo.
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

_INFER_DIR = Path(__file__).resolve().parent.parent      # inference/
_REPO_ROOT = _INFER_DIR.parent                            # repov6/ (per lib/, solo nei gate)
for _p in (str(_INFER_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
