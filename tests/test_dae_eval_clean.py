"""Test tools/dae_eval_clean.py — funzioni pure (nessuna rete/TF).

Pattern repo: sys.path.insert(tools) + import delle sole funzioni pure."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
_TOOL = Path(__file__).resolve().parent.parent / "tools" / "dae_eval_clean.py"
if not _TOOL.exists():
    pytest.skip(f"fuori dal perimetro pubblicato: {_TOOL.name}", allow_module_level=True)

from dae_eval_clean import clean_stop_stats, extract_metrics  # noqa: E402


# ---- clean_stop_stats ----

def test_clean_stop_stats_stop_coincide_col_best():
    ap = [0.3, 0.5, 0.7, 0.6, 0.4]
    stats = clean_stop_stats(ap, stop_epoch=2)
    assert stats["best_epoch_clean"] == 2
    assert stats["auc_pr_clean_at_best"] == 0.7
    assert stats["auc_pr_clean_at_stop"] == 0.7
    assert stats["delta_clean"] == 0.0


def test_clean_stop_stats_stop_prima_del_picco():
    ap = [0.3, 0.5, 0.7, 0.6, 0.4]
    stats = clean_stop_stats(ap, stop_epoch=1)
    assert stats["best_epoch_clean"] == 2
    assert stats["auc_pr_clean_at_best"] == 0.7
    assert stats["auc_pr_clean_at_stop"] == 0.5
    assert abs(stats["delta_clean"] - (0.5 - 0.7)) < 1e-12
    assert stats["delta_clean"] < 0.0  # stop prima del picco: costo negativo


def test_clean_stop_stats_picco_sulla_curva_pulita_puo_differire():
    # il picco pulito e' altrove rispetto a un ipotetico stop scelto sull'oracolo contaminato
    ap = [0.1, 0.2, 0.9, 0.3, 0.2]
    stats = clean_stop_stats(ap, stop_epoch=4)
    assert stats["best_epoch_clean"] == 2
    assert stats["auc_pr_clean_at_stop"] == 0.2
    assert stats["delta_clean"] == 0.2 - 0.9


# ---- extract_metrics ----

def test_extract_metrics_separazione_perfetta():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_score = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 1.0])
    ap, mcc, fpr = extract_metrics(y_true, y_score, threshold=0.5)
    assert ap == 1.0
    assert mcc == 1.0
    assert fpr == 0.0


def test_extract_metrics_tutti_predetti_positivi_fpr_1():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.9, 0.9, 0.9, 0.9])
    ap, mcc, fpr = extract_metrics(y_true, y_score, threshold=0.1)
    assert fpr == 1.0


def test_extract_metrics_ritorna_tupla_di_3_float():
    y_true = np.array([0, 1, 0, 1, 0])
    y_score = np.array([0.2, 0.7, 0.4, 0.6, 0.1])
    out = extract_metrics(y_true, y_score, threshold=0.5)
    assert len(out) == 3
    assert all(isinstance(v, float) for v in out)
