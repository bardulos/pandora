"""Test a fondo (unitari + fuzz Hypothesis) delle funzioni di caratterizzazione dell'uscita del DAE:
residui, sbiancamento Ledoit-Wolf, norme L1/L2, curve PR/ROC. Chiusura cap2 (pilastro dae).
"""
import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from lib.dae.evaluate import (compute_scores_and_residuals, derive_whitening,
                              mse_binary_score, pr_and_roc_curves, score_l1,
                              score_l2, whiten_residuals)
from lib.utils import N_FEATURES


# ---- compute_scores_and_residuals (integrazione TF: predict_fn deterministica) ----

def test_compute_scores_and_residuals_matches():
    import tensorflow as tf
    rng = np.random.default_rng(1)
    X = rng.standard_normal((123, N_FEATURES)).astype(np.float32)

    def predict_fn(t):
        return tf.constant(np.asarray(t) * 0.5, dtype=tf.float32)

    scores, resid = compute_scores_and_residuals(predict_fn, X, chunk_size=50)
    assert scores.shape == (123,) and resid.shape == (123, N_FEATURES)
    assert resid.dtype == np.float32 and scores.dtype == np.float32
    yhat = X * 0.5
    np.testing.assert_allclose(resid, yhat - X, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(scores, mse_binary_score(yhat, X), rtol=1e-5, atol=1e-5)


def test_compute_scores_and_residuals_chunk_invariant():
    import tensorflow as tf
    rng = np.random.default_rng(2)
    X = rng.standard_normal((200, N_FEATURES)).astype(np.float32)

    def predict_fn(t):
        return tf.constant(np.asarray(t) * 0.3 + 0.1, dtype=tf.float32)

    s1, r1 = compute_scores_and_residuals(predict_fn, X, chunk_size=200)
    s2, r2 = compute_scores_and_residuals(predict_fn, X, chunk_size=17)
    np.testing.assert_array_equal(r1, r2)
    np.testing.assert_array_equal(s1, s2)


# ---- derive_whitening usa SOLO i benigni (mu = media benigna, non contaminata) ----

def test_derive_whitening_benign_only():
    rng = np.random.default_rng(3)
    R = np.vstack([rng.standard_normal((300, 5)),
                   rng.standard_normal((100, 5)) + 50]).astype(np.float32)
    attack = np.array(["Benign"] * 300 + ["AttackA"] * 100, dtype=object)
    mu, L, sigma_R, shrink, src = derive_whitening(R, attack)
    # mu ~ media benigna (vicino a 0), NON contaminata dalle attack a +50
    assert np.abs(mu).max() < 1.0
    assert mu.shape == (5,) and L.shape == (5, 5)


# ---- derive_whitening: shapes + proprietà cov(R_w|benign) ≈ I ----

def test_derive_whitening_shapes_91():
    rng = np.random.default_rng(4)
    R = rng.standard_normal((600, 91)).astype(np.float32)
    attack = np.array(["Benign"] * 480 + ["AttackA"] * 120, dtype=object)
    mu, L, sigma_R, shrink, src = derive_whitening(R, attack)
    assert mu.shape == (91,) and L.shape == (91, 91) and sigma_R.shape == (91,)
    assert np.isfinite(L).all() and np.isfinite(mu).all() and np.isfinite(sigma_R).all()
    assert (sigma_R >= 0).all()
    assert 0.0 <= shrink <= 1.0
    assert src in ("precision", "covariance_fallback")


def test_derive_whitening_whitens_benign_to_identity():
    # dopo lo sbiancamento, la covarianza dei residui BENIGNI ≈ I (è lo scopo del whitening).
    # Setup BEN CONDIZIONATO + N grande (come i dati reali: 91 feat, 1,7M benigni, shrinkage≈3e-4):
    # così LedoitWolf non shrinka e cov(R_w|benign) → I stretto.
    rng = np.random.default_rng(0)
    D, N = 12, 20000
    Q, _ = np.linalg.qr(rng.standard_normal((D, D)))          # rotazione ortogonale
    eig = rng.uniform(0.5, 2.0, D)                            # autovalori in [0.5,2] (cond ≈ 4)
    Lc = np.linalg.cholesky((Q * eig) @ Q.T)                  # fattore della cov vera
    R_ben = (rng.standard_normal((N, D)) @ Lc.T + 3.0).astype(np.float32)
    R_att = (rng.standard_normal((300, D)) @ Lc.T + 20.0).astype(np.float32)
    R = np.vstack([R_ben, R_att])
    attack = np.array(["Benign"] * N + ["AttackA"] * 300, dtype=object)
    mu, L, sigma_R, shrink, src = derive_whitening(R, attack)
    assert shrink < 0.05                                       # dati ben condizionati → shrinkage piccolo
    R_ben_w = whiten_residuals(R_ben, mu, L)
    cov = np.cov(R_ben_w, rowvar=False)
    assert np.allclose(np.diag(cov), 1.0, atol=0.1)           # diag ≈ 1
    off = cov - np.diag(np.diag(cov))
    assert np.abs(off).max() < 0.1                             # off-diag ≈ 0


# ---- whiten_residuals: formula + bit-exact in-place / chunk-invariant (FUZZ) ----

def test_whiten_residuals_formula():
    R = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    mu = np.array([0.5, 1.0])
    L = np.array([[2.0, 0.0], [1.0, 3.0]])
    got = whiten_residuals(R, mu, L)
    exp = (R.astype(np.float64) - mu) @ L
    np.testing.assert_allclose(got, exp, rtol=1e-6)


@settings(max_examples=60)
@given(seed=st.integers(0, 10_000), chunk=st.integers(1, 200))
def test_whiten_residuals_inplace_bitexact(seed, chunk):
    rng = np.random.default_rng(seed)
    N, D = 137, 13
    R = rng.standard_normal((N, D)).astype(np.float32)
    mu = rng.standard_normal(D)
    L = np.tril(rng.standard_normal((D, D)))
    ref = whiten_residuals(R.copy(), mu, L)                    # out-of-place, chunk default
    inp = R.copy()
    got = whiten_residuals(inp, mu, L, out=inp)               # in-place
    assert got is inp
    assert np.array_equal(ref, got)                           # in-place == out-of-place
    assert np.array_equal(ref, whiten_residuals(R.copy(), mu, L, chunk_size=chunk))  # chunk-invariant


# ---- score_l1 / score_l2 ----

def test_score_l1_l2_known():
    R_w = np.array([[3.0, -4.0], [1.0, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(score_l1(R_w), [3.5, 1.0], rtol=1e-6)      # (3+4)/2, (1+1)/2
    np.testing.assert_allclose(score_l2(R_w), [12.5, 1.0], rtol=1e-6)     # (9+16)/2, (1+1)/2


@settings(max_examples=60)
@given(seed=st.integers(0, 10_000), n=st.integers(1, 50), d=st.integers(1, 20))
def test_score_l1_l2_nonneg_shape(seed, n, d):
    rng = np.random.default_rng(seed)
    R_w = rng.standard_normal((n, d)).astype(np.float32)
    l1, l2 = score_l1(R_w), score_l2(R_w)
    assert l1.shape == (n,) and l2.shape == (n,)
    assert (l1 >= 0).all() and (l2 >= 0).all()


# ---- pr_and_roc_curves ----

def test_pr_and_roc_curves_ranges():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, size=500)
    s = rng.random(500)
    p, r, fpr, tpr = pr_and_roc_curves(y, s)
    for arr in (p, r, fpr, tpr):
        assert arr.ndim == 1
        assert (arr >= -1e-9).all() and (arr <= 1 + 1e-9).all()
    assert np.all(np.diff(fpr) >= -1e-9) and np.all(np.diff(tpr) >= -1e-9)  # ROC monotona
