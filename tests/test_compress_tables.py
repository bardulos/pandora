"""Test TDD per la logica pura di tools/compress_tables.py (build_rows).

Verifica il calcolo dei delta (nuovo vs Optuna 6 semi) e la presenza dei campi.
"""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
_TOOL = Path(__file__).resolve().parent.parent / "tools" / "compress_tables.py"
if not _TOOL.exists():
    pytest.skip(f"fuori dal perimetro pubblicato: {_TOOL.name}", allow_module_level=True)

from compress_tables import build_rows  # noqa: E402


def _finalists():
    return [
        {"trial_id": "tA", "trial_num": "8",   "opt_ap_mean": 0.90, "opt_ap_std": 0.012},
        {"trial_id": "tB", "trial_num": "187", "opt_ap_mean": 0.85, "opt_ap_std": 0.008},
    ]


def test_build_rows_has_fields():
    base = {"tA": [0.90] * 6, "tB": [0.85] * 6}
    extra = [{"trial_id": "tA", "seed": 2025, "ap": 0.92, "mcc": 0.6}]
    rows = build_rows(_finalists(), base, extra)
    r = {x["trial_id"]: x for x in rows}
    for k in ("new_ap_mean", "new_ap_std", "d_ap_mean", "d_ap_std",
              "mcc_mean", "mcc_std", "n_ap", "n_mcc", "opt_ap_mean", "opt_ap_std"):
        assert k in r["tA"], k


def test_delta_ap_mean_sign():
    # tA: 6 base a 0.90 + 1 extra a 0.96 → media > 0.90 → delta positivo
    base = {"tA": [0.90] * 6, "tB": [0.85] * 6}
    extra = [{"trial_id": "tA", "seed": 2025, "ap": 0.96, "mcc": 0.6}]
    rows = {x["trial_id"]: x for x in build_rows(_finalists(), base, extra)}
    assert rows["tA"]["d_ap_mean"] > 0
    assert rows["tA"]["n_ap"] == 7 and rows["tA"]["n_mcc"] == 1


def test_no_extra_delta_zero():
    # tB senza extra → new == optuna (entro epsilon) → delta ~ 0
    base = {"tA": [0.90] * 6, "tB": [0.85] * 6}
    extra = []
    rows = {x["trial_id"]: x for x in build_rows(_finalists(), base, extra)}
    assert abs(rows["tB"]["d_ap_mean"]) < 1e-9
    assert rows["tB"]["n_mcc"] == 0


def test_missing_base_uses_extra_only():
    # tA senza base (reconstruct non-clean) → new ap su soli extra
    base = {"tA": [], "tB": [0.85] * 6}
    extra = [{"trial_id": "tA", "seed": 2025, "ap": 0.88, "mcc": 0.5},
             {"trial_id": "tA", "seed": 2026, "ap": 0.90, "mcc": 0.5}]
    rows = {x["trial_id"]: x for x in build_rows(_finalists(), base, extra)}
    assert rows["tA"]["n_ap"] == 2
    assert math.isfinite(rows["tA"]["new_ap_mean"])
