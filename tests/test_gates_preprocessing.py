"""Gate-test del Pilastro 1: riproduzione delle righe spine-gate del preprocessing contro
docs/reference_numbers.json. Leggono gli artefatti prodotti dal re-run full; se assenti, i
test fanno skip (anello interno PT/FZ resta verde indipendentemente).

Righe coperte: INL-n_features, INL-rows_train_val_test, INL-n_train_benign (esatti),
C1-F2 (+SRC_PORT ri-derivata reale), C1-F1 (dati Spearman 39->34).
"""

import json
import os
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ORACLE_PATH = PROJECT_ROOT / "docs" / "reference_numbers.json"
if not _ORACLE_PATH.exists():
    pytest.skip("gate da workstation: richiede runs/ e docs/reference_numbers.json (oracolo dei "
                "numeri spine), assenti su questo clone", allow_module_level=True)
ORACLE = json.loads(_ORACLE_PATH.read_text())
RUN = PROJECT_ROOT / os.environ.get("PREPROC_RUN", "runs/preprocessing")
TRANSFORM = RUN / "transform_cse"
VERIFY = RUN / "verify_cse"


def _load(path: Path) -> dict:
    if not path.exists():
        pytest.skip(f"gate da workstation: richiede runs/ (artefatti del re-run completo del "
                    f"preprocessing), assenti su questo clone: {path}")
    return json.loads(path.read_text())


# ---- INL-n_features: 91 = 34 continue + 57 binarie (esatto) ----

def test_gate_inl_n_features():
    fo = _load(TRANSFORM / "feature_order.json")
    exp = ORACLE["INL-n_features"]["valore"]
    assert len(fo["order"]) == exp["total"] == 91
    assert len(fo["continuous"]) == exp["continuous"] == 34
    assert len(fo["binary"]) == exp["binary"] == 57


# ---- INL-rows_train_val_test: conteggi split esatti ----

def test_gate_inl_rows_train_val_test():
    meta = _load(TRANSFORM / "transform_meta.json")
    exp = ORACLE["INL-rows_train_val_test"]["valore"]
    assert meta["n_train"] == exp["n_train"]
    assert meta["n_val"] == exp["n_val"]
    assert meta["n_test"] == exp["n_test"]


# ---- INL-n_train_benign: train tutto benigno (esatto) ----

def test_gate_inl_n_train_benign():
    meta = _load(TRANSFORM / "transform_meta.json")
    exp = ORACLE["INL-n_train_benign"]["valore"]
    assert meta["n_train_benign"] == exp["n_train_benign"]
    assert meta["n_train_malicious"] == exp["n_train_malicious"] == 0


# ---- C1-F2: +SRC_PORT ri-derivata = numero reale (non il NaN documentato) ----

def test_gate_c1f2_srcport_is_real_number():
    vs = _load(VERIFY / "verify_stats.json")
    srcport = vs["srcport_dup_pct_benign"]
    assert srcport is not None, "+SRC_PORT deve essere ri-derivata dallo spine, non NaN"
    assert 0.0 <= srcport <= 100.0
    # la voce oracolo era null (parquet stage8 assente in repo_v3): qui diventa reale
    assert ORACLE["C1-F2"]["valore"]["duplicati_pct"]["+SRC_PORT"] is None


# ---- C1-F1: dati Spearman, dimensionalita' 39 (pre) -> 34 (post) ----

def test_gate_c1f1_spearman_dims():
    vs = _load(VERIFY / "verify_stats.json")
    sp = vs["spearman"]
    exp = ORACLE["C1-F1"]["valore"]
    assert sp["n_cont_pre"] == exp["n_cont_pre"] == 39
    assert sp["n_cont_post"] == exp["n_cont_post"] == 34
    # la matrice non e' salvata come scalare: si verifica la riproducibilita' dei dati
    assert sp["redundant_pairs_post"] is not None and len(sp["redundant_pairs_post"]) >= 1
