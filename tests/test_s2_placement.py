"""Collocazione delle pseudo nel piano (lib/secondo_stadio/pseudo_placement.py):
un-whitening esatto (identita' bit-exact; roundtrip con L invertibile), gate di fedelta',
logit grezzo pre-sigmoide == logit(sigmoide) fuori saturazione."""
import numpy as np
import pytest

from lib.secondo_stadio import fusione as F
from lib.secondo_stadio.pseudo_placement import (gate_unwhiten, load_unwhitening,
                                                 pa_raw_logit, unwhiten_sdae)
from lib.utils import BIN_SLICE


def test_unwhiten_identity_recovers_mse():
    rng = np.random.default_rng(0)
    R = rng.normal(size=(50, 91))
    mu, Linv = np.zeros(91), np.eye(91)            # whitening identita': R_w == R
    s = unwhiten_sdae(R, mu, Linv)
    np.testing.assert_allclose(s, np.mean(R[:, BIN_SLICE] ** 2, axis=1), rtol=1e-12)


def test_unwhiten_roundtrip_with_random_whitening():
    rng = np.random.default_rng(1)
    R = rng.normal(size=(80, 91))
    mu = rng.normal(size=91)
    A = rng.normal(size=(91, 91)) * 0.1 + np.eye(91)   # ben condizionata
    L = np.linalg.cholesky(A @ A.T)
    R_w = (R - mu) @ L                              # whitening come in cache
    s = unwhiten_sdae(R_w, mu, np.linalg.inv(L))
    np.testing.assert_allclose(s, np.mean(R[:, BIN_SLICE] ** 2, axis=1), rtol=1e-8)


def test_gate_unwhiten_zero_on_consistent_data():
    rng = np.random.default_rng(2)
    R = rng.normal(size=(60, 91))
    mu = rng.normal(size=91)
    L = np.eye(91) * 2.0
    R_w = (R - mu) @ L
    sdae = np.mean(R[:, BIN_SLICE] ** 2, axis=1)
    g = gate_unwhiten(R_w, sdae, mu, np.linalg.inv(L))
    assert g < 1e-10                                # coerente per costruzione
    g_bad = gate_unwhiten(R_w, sdae + 0.5, mu, np.linalg.inv(L))
    assert g_bad > 0.4                              # incoerenza rilevata


def test_load_unwhitening_from_npz(phi_cache_dir):
    mu, Linv = load_unwhitening(phi_cache_dir / "whitening_params.npz")
    assert mu.shape == (91,)
    np.testing.assert_allclose(Linv, np.eye(91))    # fixture: L = I


def test_pa_raw_logit_matches_sigmoid_inverse():
    """Fuori saturazione, il logit grezzo pre-sigmoide coincide con F.logit(predict)."""
    from lib.secondo_stadio.model import build_mlp
    model = build_mlp({"h1": 8, "n_layers": 2, "ratio": 0.5, "dropout": 0.1,
                       "l2_reg": 0.0})
    rng = np.random.default_rng(3)
    phi = rng.normal(size=(40, 107)).astype(np.float32) * 0.1   # input piccoli: no saturazione
    raw = pa_raw_logit(model, phi)
    proba = model.predict(phi, verbose=0, batch_size=40).ravel()
    np.testing.assert_allclose(raw, F.logit(proba), atol=1e-4)
