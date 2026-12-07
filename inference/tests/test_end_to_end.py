"""Inferenza end-to-end del pacchetto (load_weights -> _process_rows): CSV reale -> alert.
Skippato se i pesi npz canonici non sono presenti (deploy senza modello)."""
import csv as _csv
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import infer

_INFER = Path(__file__).resolve().parent.parent
_WD = _INFER / "modelli"
_SAMPLE = _INFER.parent / "data" / "samples" / "cse_raw_diverse.csv"
_HAVE = (_WD / "produzione" / "cse" / "dae.npz").exists() and (_WD / "produzione" / "cse" / "pa.npz").exists()


@pytest.mark.skipif(not (_HAVE and _SAMPLE.exists()), reason="pesi cse / campione non presenti")
def test_load_weights_shapes_and_fold():
    w = infer.load_weights(_WD, "cse", mode="A")
    assert w["_dataset"] == "cse" and w["_mode"] == "A"
    assert len(w["feature_order"]) == 91
    for k in ("W0_fused_z", "W0_fused_r", "b0_fused", "fusion_params"):
        assert k in w
    # Mod A: ramo union spento (theta_union = +inf)
    assert not np.isfinite(w["fusion_params"]["theta_union"])
    wB = infer.load_weights(_WD, "cse", mode="B")
    assert np.isfinite(wB["fusion_params"]["theta_union"])   # Mod B: union attivo


@pytest.mark.skipif(not (_HAVE and _SAMPLE.exists()), reason="pesi cse / campione non presenti")
def test_dae_solo_threshold_mode_invariant():
    """DAE-solo (tau_dae@p99) deriva SEMPRE da soglie['B'] -> identico in --mode A e --mode B; la
    maschera anomaly_dae (solo --test) coincide fra le due modalita' (self-check gratuito) ed e'
    esattamente {s_dae > tau_dae_solo}."""
    with open(_SAMPLE, newline="") as f:
        rows = list(_csv.DictReader(f))
    args = SimpleNamespace(test=True, sigma_k=3.0)
    wA = infer.load_weights(_WD, "cse", mode="A")
    wB = infer.load_weights(_WD, "cse", mode="B")
    assert "tau_dae_solo" in wA and wA["tau_dae_solo"] == wB["tau_dae_solo"] > 0
    _, _, _, dae_A = infer._process_rows(rows, wA, args, io.StringIO())
    _, _, _, dae_B = infer._process_rows(rows, wB, args, io.StringIO())
    assert dae_A is not None and np.array_equal(dae_A, dae_B)      # A ≡ B
    X = infer.csv_to_features(rows, wA["feature_order"], wA["scaler_params"], wA["log_features"])
    z, Y_hat = infer.forward_dae(X, wA)
    s_dae, _, _ = infer.compute_scores_fused(X, Y_hat, z, wA)
    assert np.array_equal(dae_A, s_dae > wA["tau_dae_solo"])       # coerenza con la definizione


@pytest.mark.skipif(not (_HAVE and _SAMPLE.exists()), reason="pesi cse / campione non presenti")
def test_end_to_end_scores_finite():
    with open(_SAMPLE, newline="") as f:
        rows = list(_csv.DictReader(f))
    w = infer.load_weights(_WD, "cse", mode="A")
    X = infer.csv_to_features(rows, w["feature_order"], w["scaler_params"], w["log_features"])
    z, Y_hat = infer.forward_dae(X, w)
    s_dae, s_pa, logit = infer.compute_scores_fused(X, Y_hat, z, w)
    assert np.isfinite(s_dae).all() and np.isfinite(logit).all()
    assert (s_dae >= 0).all() and ((s_pa >= 0) & (s_pa <= 1)).all()
