"""Test WP-3b(i) — tools/pa_bce_stopper.py (funzioni pure + analisi su JSON sintetici).

Pattern repo: sys.path.insert(tools) + import delle funzioni pure (niente figura)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
_TOOL = Path(__file__).resolve().parent.parent / "tools" / "pa_bce_stopper.py"
if not _TOOL.exists():
    pytest.skip(f"fuori dal perimetro pubblicato: {_TOOL.name}", allow_module_level=True)

from pa_bce_stopper import analyze, realistic_es_min  # noqa: E402


# ---------------------------------------------------------------- realistic_es_min
def test_monotona_decrescente_stop_censurato():
    curve = list(np.linspace(1.0, 0.1, 50))
    ep, scattato = realistic_es_min(curve, patience=15)
    assert scattato is False          # migliora sempre: la patience non scatta mai
    assert ep == 49                   # il best è l'ultima epoca


def test_minimo_interno_stop_scattato():
    # discesa fino a ep10, poi risalita netta: la patience scatta e restituisce ep10
    curve = list(np.linspace(1.0, 0.1, 11)) + [0.5] * 20
    ep, scattato = realistic_es_min(curve, patience=15)
    assert scattato is True
    assert ep == 10


def test_patience_conta_epoche_senza_miglioramento():
    # 5 epoche piatte dopo il minimo: con patience 5 scatta, con patience 6 no
    curve = [1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    ep5, sc5 = realistic_es_min(curve, patience=5)
    assert (ep5, sc5) == (1, True)
    ep6, sc6 = realistic_es_min(curve, patience=6)
    assert (ep6, sc6) == (1, False)


@settings(max_examples=200, deadline=None)
@given(st.lists(st.floats(min_value=0.0, max_value=10.0, allow_nan=False), min_size=1, max_size=120),
       st.integers(min_value=1, max_value=30))
def test_fuzz_best_ep_e_il_minimo_del_prefisso(curve, patience):
    """Proprietà: l'epoca restituita è SEMPRE l'argmin del prefisso osservato fino allo stop."""
    ep, scattato = realistic_es_min(curve, patience)
    assert 0 <= ep < len(curve)
    if scattato:
        prefisso = curve[:ep + patience + 1]      # il training si ferma patience epoche dopo il best
    else:
        prefisso = curve
    assert curve[ep] == min(prefisso)
    # il best riportato non è mai peggiore di qualunque valore visto prima di lui
    assert all(curve[ep] <= v for v in curve[:ep])


@settings(max_examples=100, deadline=None)
@given(st.lists(st.floats(min_value=0.01, max_value=10.0, allow_nan=False), min_size=2, max_size=80))
def test_fuzz_curva_strettamente_decrescente_mai_stop(vals):
    curve = sorted(set(vals), reverse=True)
    if len(curve) < 2:
        return
    ep, scattato = realistic_es_min(curve, patience=1)
    assert scattato is False
    assert ep == len(curve) - 1


# ---------------------------------------------------------------- analyze su JSON sintetici
def _fake_json(seed: int, n: int = 40) -> dict:
    """Curva vera con picco a ep25; BCE monotona decrescente (caso canonico: stop censurato)."""
    rng = np.random.default_rng(seed)
    c4 = np.concatenate([np.linspace(0.5, 0.95, 26), np.full(n - 26, 0.93)])
    c4 = (c4 + rng.normal(0, 0.001, n)).tolist()
    c3 = c4                                             # monitor qualunque, serve solo per e_deploy_c3
    bce = np.linspace(0.5, 0.05, n).tolist()
    return {"seed": seed, "n_epochs": n,
            "history_3_mccbal_pseudo_fixedp99": c3,
            "history_4_mccbal_true": c4,
            "loss_monitor_pseudo": bce}


def test_analyze_end_to_end(tmp_path):
    for s in (7, 42):
        (tmp_path / f"seed_{s}.json").write_text(json.dumps(_fake_json(s)))
    rows = analyze(tmp_path)
    assert [r["seed"] for r in rows] == [7, 42]
    for r in rows:
        assert r["stop_scattato"] == 0                  # BCE monotona → censurato
        assert r["e_stop_bce"] == r["n"] - 1
        assert r["argmin_bce"] == r["n"] - 1
        assert r["delta_mccbal_bce"] <= 0               # costo mai positivo per costruzione


def test_analyze_json_senza_bce_da_errore(tmp_path):
    d = _fake_json(7)
    del d["loss_monitor_pseudo"]
    (tmp_path / "seed_7.json").write_text(json.dumps(d))
    with pytest.raises(SystemExit):
        analyze(tmp_path)


def test_analyze_dir_vuota_da_errore(tmp_path):
    with pytest.raises(SystemExit):
        analyze(tmp_path)
