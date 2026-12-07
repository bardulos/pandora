"""Test TDD per la logica pura di tools/select_shortlist.py.

Copre `compute_shortlist`: dato un pool di trial COMPLETE (ap_mean, ap_std), calcola K canonico
(PCS top-t @conf, draws fissi, seme fisso) e restituisce i top-K ordinati per ap_mean. Riusa le
funzioni validate di lib.search.shortlist.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
_TOOL = Path(__file__).resolve().parent.parent / "tools" / "select_shortlist.py"
if not _TOOL.exists():
    pytest.skip(f"fuori dal perimetro pubblicato: {_TOOL.name}", allow_module_level=True)

from select_shortlist import compute_shortlist  # noqa: E402


def _rows(n=120, seed=0):
    """n trial sintetici con ap_mean decrescente + ap_std plausibile."""
    rng = np.random.default_rng(seed)
    means = np.sort(rng.uniform(0.80, 0.95, n))[::-1]
    stds = rng.uniform(0.008, 0.020, n)
    return [{"trial_num": i, "ap_mean": float(means[i]), "ap_std": float(stds[i]),
             "ray_dir": f"/fake/_run_trainable_{i:04d}", "source": "new"} for i in range(n)]


def test_returns_K_and_top():
    res = compute_shortlist(_rows(), t=3, conf=0.80)
    assert "K" in res and "top" in res
    assert isinstance(res["K"], int)
    assert len(res["top"]) == res["K"]


def test_top_sorted_by_ap_desc():
    res = compute_shortlist(_rows(), t=3, conf=0.80)
    aps = [r["ap_mean"] for r in res["top"]]
    assert aps == sorted(aps, reverse=True)


def test_K_within_pool():
    rows = _rows(n=100)
    res = compute_shortlist(rows, t=3, conf=0.80)
    assert 1 <= res["K"] <= len(rows)


def test_higher_conf_gives_larger_or_equal_K():
    rows = _rows()
    k80 = compute_shortlist(rows, t=3, conf=0.80)["K"]
    k90 = compute_shortlist(rows, t=3, conf=0.90)["K"]
    k99 = compute_shortlist(rows, t=3, conf=0.99)["K"]
    assert k80 <= k90 <= k99


def test_deterministic_same_seed():
    rows = _rows()
    a = compute_shortlist(rows, t=3, conf=0.80, rng_seed=99)["K"]
    b = compute_shortlist(rows, t=3, conf=0.80, rng_seed=99)["K"]
    assert a == b


def test_reports_sigma_se():
    res = compute_shortlist(_rows(), t=3, conf=0.80)
    assert res["sigma"] > 0
    assert res["se"] > 0
    assert res["se"] < res["sigma"]   # SE = sigma/sqrt(MAX_T) < sigma


def test_passthrough_fields_preserved():
    """I campi extra (ray_dir, source, trial_num) sopravvivono nella selezione."""
    res = compute_shortlist(_rows(), t=3, conf=0.80)
    for r in res["top"]:
        assert "ray_dir" in r and "source" in r and "trial_num" in r


def test_empty_pool_raises():
    with pytest.raises((ValueError, SystemExit)):
        compute_shortlist([], t=3, conf=0.80)
