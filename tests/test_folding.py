"""A3 / GATE 2 — fold of whitening+standardisation into the 1st PA layer.

The fold is an algebraic IDENTITY: the fused forward (pre-composed weights) must match the explicit
forward (z_s/r_w rebuilt and concatenated). The identity does not depend on the weight values -> it is
checked on synthetic weights/inputs with the v6 shapes (DAE 91/112/80/16, PA 107->420->258->1, whitening
91x91). Gate: max|delta| on h0 <= 1e-6, zero (non-borderline) divergences in the downstream decisions.
Self-contained (numpy+infer only)."""
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import infer

N_FEAT, EXP, MID, BTL, H1, H2 = 91, 112, 80, 16, 420, 258


def _synth_weights(rng):
    def glorot(shape):
        return (rng.standard_normal(shape) * np.sqrt(1.0 / shape[0])).astype(np.float32)

    w = {
        "W_enc_exp": glorot((N_FEAT, EXP)), "b_enc_exp": (rng.standard_normal(EXP) * 0.1).astype(np.float32),
        "W_enc_mid": glorot((EXP, MID)), "b_enc_mid": (rng.standard_normal(MID) * 0.1).astype(np.float32),
        "W_btl": glorot((MID, BTL)), "b_btl": (rng.standard_normal(BTL) * 0.1).astype(np.float32),
        "W_dec_mid": glorot((BTL, MID)), "b_dec_mid": (rng.standard_normal(MID) * 0.1).astype(np.float32),
        "W_dec_exp": glorot((MID, EXP)), "b_dec_exp": (rng.standard_normal(EXP) * 0.1).astype(np.float32),
        "W_out_cont": glorot((EXP, 34)), "b_out_cont": (rng.standard_normal(34) * 0.1).astype(np.float32),
        "W_out_bin": glorot((EXP, 57)), "b_out_bin": (rng.standard_normal(57) * 0.1).astype(np.float32),
        "pa_W0": glorot((BTL + N_FEAT, H1)), "pa_b0": (rng.standard_normal(H1) * 0.1).astype(np.float32),
        "pa_W1": glorot((H1, H2)), "pa_b1": (rng.standard_normal(H2) * 0.1).astype(np.float32),
        "pa_W_out": glorot((H2, 1)), "pa_b_out": (rng.standard_normal(1) * 0.1).astype(np.float32),
        "pa_n_layers": 2,
        "mu_z": (rng.standard_normal(BTL)).astype(np.float32),
        "sigma_z": (rng.uniform(0.5, 2.0, BTL)).astype(np.float32),
        "mu_R": (rng.standard_normal(N_FEAT) * 0.1).astype(np.float32),
    }
    # whitening W = Cholesky of Sigma^-1, Sigma ~ I + small SPD perturbation (residuals ~standardised).
    A = rng.standard_normal((N_FEAT, N_FEAT)) * 0.05
    Sigma = np.eye(N_FEAT) + A @ A.T
    w["W"] = np.linalg.cholesky(np.linalg.inv(Sigma)).astype(np.float32)
    w["sigma_R"] = np.sqrt(np.diag(Sigma)).astype(np.float32)
    return w


def test_fold_identity_h0_le_1e6():
    """GATE 2: max|delta| on h0 (fused vs explicit) <= 1e-6."""
    rng = np.random.default_rng(0)
    w = _synth_weights(rng)
    infer.compute_fold(w)
    X = rng.standard_normal((256, N_FEAT)).astype(np.float32)
    delta = infer._verify_fold(w, X)
    assert delta <= 1e-6, f"fold h0 max|delta|={delta:.3e} > 1e-6"


def test_fold_logit_identity_and_binary_decisions():
    """Full fused vs explicit forward: the logit matches, zero non-borderline binary divergences."""
    rng = np.random.default_rng(1)
    w = _synth_weights(rng)
    infer.compute_fold(w)
    X = rng.standard_normal((512, N_FEAT)).astype(np.float32)
    z, Y_hat = infer.forward_dae(X, w)
    _, _, logit_fused = infer.compute_scores_fused(X, Y_hat, z, w)

    R = (Y_hat - X).astype(np.float32)
    Z_s = (z - w["mu_z"]) / np.maximum(w["sigma_z"], np.float32(1e-8))
    R_w = (R - w["mu_R"]) @ w["W"]
    h = np.maximum(0, np.concatenate([Z_s, R_w], axis=1) @ w["pa_W0"] + w["pa_b0"])
    h = np.maximum(0, h @ w["pa_W1"] + w["pa_b1"])
    logit_expl = (h @ w["pa_W_out"] + w["pa_b_out"]).ravel().astype(np.float32)

    d = np.abs(logit_fused.astype(np.float64) - logit_expl.astype(np.float64))
    assert d.max() <= 1e-5, f"logit max|delta|={d.max():.3e}"
    for thr in (-1.0, 0.0, 1.0):
        flip = (logit_fused > thr) != (logit_expl > thr)
        if flip.any():   # any flips ONLY on numerical borderline cases, never "real" decisions
            assert np.all(np.abs(logit_expl[flip] - thr) < 1e-4), \
                f"divergenza binaria non-borderline a soglia {thr}"


def test_s_dae_is_mse_on_57_binaries():
    """s_dae = MSE of the residual on the 57 binaries [34:91] only, invariant to the sign."""
    rng = np.random.default_rng(2)
    w = _synth_weights(rng)
    infer.compute_fold(w)
    X = rng.standard_normal((100, N_FEAT)).astype(np.float32)
    z, Y_hat = infer.forward_dae(X, w)
    s_dae, _, _ = infer.compute_scores_fused(X, Y_hat, z, w)
    R = (Y_hat - X).astype(np.float32)
    expected = np.mean(R[:, 34:91] ** 2, axis=1)
    assert np.allclose(s_dae, expected, atol=1e-6)
    assert (s_dae >= 0).all()


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 2**31 - 1))
def test_fuzz_fold_identity(seed):
    """Fold identity on random weights/inputs (v6 shapes): always <= 1e-6."""
    rng = np.random.default_rng(seed)
    w = _synth_weights(rng)
    infer.compute_fold(w)
    X = rng.standard_normal((64, N_FEAT)).astype(np.float32)
    assert infer._verify_fold(w, X) <= 1e-6
