"""tests/test_dae_569_bitexact.py — GATE bit-exact del modello congelato #569 (seme 2034).

Wrapper pytest del gate `tools/gate_569_bitexact.py`: verifica che il forward del DAE #569
(`build_dae` + pesi .h5 congelati) riproduca `runs/dae/output_569/dae_score_val.npy`
BIT-EXACT DOPO la rimozione dei rami morti `noise_type="masking"` e `mid=0` di `build_dae`
(ex-A1 della review codice morto, docs/review_codice_morto_2026-07-02.md §1.6). E' il gate
che ha autorizzato la rimozione: se fallisse, la rimozione non sarebbe behavior-invariant
sul path congelato e andrebbe revertita col guard NotImplementedError.

Il gate gira in un SUBPROCESS (interprete fresco): la bit-exactness del forward richiede
setup_blas_env(deterministic) PRIMA dell'init di TF — condizione canonica d'inferenza
(dae_output_cache / deploy). In-process, dentro la suite, TF e' gia' inizializzato da altri
test senza quel flag e comparirebbero differenze ULP che NON sono differenze d'architettura
(in isolamento il forward e' bit-exact). Richiede gli artefatti reali: SKIP se assenti.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GATE = REPO / "tools" / "gate_569_bitexact.py"
WEIGHTS = REPO / "runs/dae/loao_fase3/weights/569/seed_2034.weights.h5"
VAL_X = Path.home() / "dae_data_91/val_X.npy"
SCORE_VAL = REPO / "runs/dae/output_569/dae_score_val.npy"

pytestmark = pytest.mark.skipif(
    not (WEIGHTS.exists() and VAL_X.exists() and SCORE_VAL.exists()),
    reason="gate da workstation: richiede runs/ (pesi #569 e cache degli score) e val_X — "
           "artefatti assenti su questo clone",
)


def _clean_env() -> dict:
    """Ambiente ripulito per il child: rimuove TF_/OMP_/MKL/OPENBLAS/KMP/oneDNN (iniettate
    nel processo pytest dall'import di TF di altri test) — cosi' il gate parte come nella
    shell fresca del forward di generazione e setup_blas_env(deterministic) reimposta da zero."""
    drop = ("TF_", "OMP_", "MKL", "OPENBLAS", "KMP_", "DNNL", "MKLDNN")
    return {k: v for k, v in os.environ.items()
            if not (k.startswith(drop) or "ONEDNN" in k)}


def test_dae_569_forward_bitexact_against_cache():
    """Il forward di #569 col build_dae POST-rimozione == dae_score_val.npy, bit per bit."""
    r = subprocess.run([sys.executable, str(GATE), "--n", "50000"],
                       capture_output=True, text=True, timeout=600, env=_clean_env())
    assert r.returncode == 0, (
        f"gate569 rc={r.returncode}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr[-2000:]}")
    assert "OK bit-exact" in r.stdout, r.stdout
