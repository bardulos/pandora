"""Metriche pure del secondo stadio (lib/secondo_stadio/metrics.py): equivalenza in forma
chiusa di mcc_bal con sklearn sui conteggi riscalati, bound [-1,1] (Hypothesis),
invarianza di scala (mcc_bal_pi a pi nativo == mcc_bal), argmax dello sweep standalone,
coerenza di mcc_at_fpr con compute_threshold."""
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.metrics import matthews_corrcoef

from lib.dae.threshold import compute_threshold
from lib.secondo_stadio import constants as C
from lib.secondo_stadio.metrics import (best_mcc_bal_standalone, mcc_at_fpr,
                                        mcc_bal, mcc_bal_pi, mcc_fpr_curve,
                                        partial_auc_mcc)


def test_mcc_bal_equals_sklearn_on_rescaled_counts():
    # conteggi INTERI esatti: fpr=50/200, recall=80/100
    n_b, n_a, fpr, recall = 200, 100, 0.25, 0.80
    y_true = np.array([0] * n_b + [1] * n_a)
    y_pred = np.array([1] * 50 + [0] * 150 + [1] * 80 + [0] * 20)
    assert mcc_bal(fpr, recall, n_b=n_b, n_a=n_a) == pytest.approx(
        matthews_corrcoef(y_true, y_pred), abs=1e-12)


def test_mcc_bal_perfect_and_random():
    assert mcc_bal(0.0, 1.0) == pytest.approx(1.0)
    assert mcc_bal(1.0, 0.0) == pytest.approx(-1.0)
    assert mcc_bal(0.3, 0.3) == pytest.approx(0.0, abs=1e-12)  # recall==fpr: nessun segnale


@given(st.floats(0.0, 1.0), st.floats(0.0, 1.0))
@settings(max_examples=300, deadline=None)
def test_mcc_bal_bounded(fpr, recall):
    v = mcc_bal(fpr, recall)
    assert -1.0 <= v <= 1.0
    assert np.isfinite(v)


@given(st.floats(0.0, 1.0), st.floats(0.0, 1.0))
@settings(max_examples=200, deadline=None)
def test_mcc_bal_pi_native_matches_mcc_bal(fpr, recall):
    # invarianza di scala dei conteggi: a pi = PI_REF le due forme coincidono
    assert mcc_bal_pi(fpr, recall, C.PI_REF) == pytest.approx(
        mcc_bal(fpr, recall), abs=1e-9)


def test_mcc_bal_pi_degrades_at_low_prevalence_with_fpr():
    # a parita' di tassi, con prevalenza che scende l'MCC cala (i FP dominano i TP)
    fpr, recall = 0.01, 0.8
    v_native = mcc_bal_pi(fpr, recall, C.PI_REF)
    v_low = mcc_bal_pi(fpr, recall, 0.001)
    assert v_low < v_native


def test_best_mcc_bal_standalone_separable():
    rng = np.random.default_rng(0)
    clf_ben = rng.uniform(0.0, 0.4, size=5000)
    clf_att = rng.uniform(0.6, 1.0, size=5000)
    best = best_mcc_bal_standalone(clf_ben, clf_att)
    assert best["mcc_bal"] > 0.9
    assert best["p_star"] in C.P_GRID
    assert best["recall"] == pytest.approx(1.0)


def test_best_mcc_bal_standalone_picks_argmax_on_grid():
    rng = np.random.default_rng(1)
    clf_ben = rng.uniform(0.0, 1.0, size=10_000)
    clf_att = rng.uniform(0.5, 1.0, size=10_000)
    best = best_mcc_bal_standalone(clf_ben, clf_att)
    for p in C.P_GRID:
        tau = float(np.percentile(clf_ben, p))
        alt = mcc_bal(float((clf_ben >= tau).mean()), float((clf_att >= tau).mean()))
        assert best["mcc_bal"] >= alt - 1e-12


def test_mcc_at_fpr_threshold_and_counts():
    rng = np.random.default_rng(2)
    clf_ben = rng.uniform(0.0, 0.5, size=2000)
    clf_att = rng.uniform(0.3, 1.0, size=1000)
    out = mcc_at_fpr(clf_ben, clf_att, fpr_target=0.01)
    assert out["tau"] == pytest.approx(compute_threshold(clf_ben, 0.01))
    assert out["fpr"] == pytest.approx(0.01, abs=0.005)
    # equivalenza con l'MCC della matrice di confusione effettiva
    y_true = np.concatenate([np.zeros(len(clf_ben)), np.ones(len(clf_att))])
    y_pred = np.concatenate([clf_ben >= out["tau"], clf_att >= out["tau"]]).astype(int)
    assert out["mcc"] == pytest.approx(matthews_corrcoef(y_true, y_pred), abs=1e-9)


def test_and_at_oppoint_gate_semantics():
    from lib.secondo_stadio.metrics import and_at_oppoint
    clf_neg = np.array([0.1, 0.9, 0.9, 0.1])
    dae_neg = np.array([0.9, 0.1, 0.9, 0.1])
    clf_pos = np.array([0.9, 0.9])
    dae_pos = np.array([0.9, 0.1])
    and_fpr, and_dr = and_at_oppoint(clf_neg, clf_pos, dae_neg, dae_pos,
                                     tau_clf=0.5, tau_dae=0.5)
    assert and_fpr == pytest.approx(0.25)   # solo il negativo con ENTRAMBI sopra soglia
    assert and_dr == pytest.approx(0.5)     # il positivo col DAE sotto soglia non passa


def test_mcc_fpr_curve_matches_mcc_at_fpr_pointwise():
    rng = np.random.default_rng(3)
    clf_ben = rng.uniform(0.0, 0.5, size=3000)
    clf_att = rng.uniform(0.3, 1.0, size=1500)
    grid = np.array([0.005, 0.01, 0.015])
    curve = mcc_fpr_curve(clf_ben, clf_att, grid)
    for f, m in zip(grid, curve):
        assert m == pytest.approx(mcc_at_fpr(clf_ben, clf_att, float(f))["mcc"], abs=1e-12)


def test_partial_auc_mcc_is_normalized_mean_bounded_and_separable():
    rng = np.random.default_rng(4)
    clf_ben = rng.uniform(0.0, 0.4, size=5000)
    clf_att = rng.uniform(0.6, 1.0, size=5000)
    val, g, m = partial_auc_mcc(clf_ben, clf_att)
    assert len(g) == C.FPM_CURVE_N and len(m) == C.FPM_CURVE_N
    assert min(m) - 1e-9 <= val <= max(m) + 1e-9        # media pesata dentro il range della curva
    assert val > 0.95                                    # separabile -> ~perfetto sul band
    g = np.asarray(g); m = np.asarray(m)                 # normalizzazione = MCC medio (trapezi/ampiezza)
    expect = np.sum((m[:-1] + m[1:]) / 2 * np.diff(g)) / (C.FPM_FPR_HI - C.FPM_FPR_LO)
    assert val == pytest.approx(expect, abs=1e-12)


def test_partial_auc_mcc_midpoint_close_to_mcc_fpr1():
    rng = np.random.default_rng(5)
    clf_ben = rng.beta(2, 6, 20000)
    clf_att = rng.beta(6, 2, 7000)
    val, _, _ = partial_auc_mcc(clf_ben, clf_att)
    mid = mcc_at_fpr(clf_ben, clf_att, 0.01)["mcc"]
    assert abs(val - mid) < 0.05   # band-mean vicino al punto a 1% (curva liscia)
