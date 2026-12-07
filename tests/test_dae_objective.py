"""Test del core AUC-PR della ricerca DAE (lib/dae/objective.py).

Parti PURE e deterministiche del nuovo motore di selezione threshold-free:
  - seed_ap            : Average Precision per-seme (NaN sui casi degeneri);
  - is_non_learning    : filtro non-apprendimento ancorato alla PREVALENZA misurata (B1);
  - aggregate_seeds    : objective = mean(AP) − K·std(AP) sui semi genuini (B2);
  - is_valid_geometry  : vincolo architetturale btl < mid < exp.

Property-test con Hypothesis dove la proprietà è generale.
"""
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from sklearn.metrics import average_precision_score

from lib.dae.objective import (aggregate_seeds, is_non_learning,
                               is_valid_geometry, seed_ap)


# ---------------------------------------------------------------- seed_ap ----

def test_seed_ap_perfect_separation_is_one():
    y_true = np.array([0, 0, 1, 1], dtype=np.int8)
    y_score = np.array([0.1, 0.2, 0.8, 0.9])
    assert seed_ap(y_true, y_score) == pytest.approx(1.0)


def test_seed_ap_nan_when_single_class():
    assert math.isnan(seed_ap(np.zeros(4, np.int8), np.array([0.1, 0.2, 0.3, 0.4])))
    assert math.isnan(seed_ap(np.ones(4, np.int8), np.array([0.1, 0.2, 0.3, 0.4])))


def test_seed_ap_constant_score_equals_prevalence():
    # AP di un classificatore costante = prevalenza della classe positiva
    y_true = np.array([0, 0, 0, 1], dtype=np.int8)  # prevalenza 0.25
    y_score = np.full(4, 0.5)
    assert seed_ap(y_true, y_score) == pytest.approx(0.25, abs=1e-9)


@st.composite
def _labels_and_scores(draw):
    n = draw(st.integers(2, 64))
    y = draw(arrays(np.int8, (n,), elements=st.integers(0, 1)))
    s = draw(arrays(np.float64, (n,),
                    elements=st.floats(0, 1, allow_nan=False, allow_infinity=False)))
    return y, s


@given(_labels_and_scores())
@settings(max_examples=200, deadline=None)
def test_seed_ap_unit_interval_or_nan(ys):
    y, s = ys
    ap = seed_ap(y, s)
    assert math.isnan(ap) or (-1e-9 <= ap <= 1.0 + 1e-9)


@given(_labels_and_scores())
@settings(max_examples=200, deadline=None)
def test_seed_ap_matches_sklearn_when_both_classes(ys):
    y, s = ys
    ap = seed_ap(y, s)
    if 0 < int(y.sum()) < len(y):
        assert ap == pytest.approx(float(average_precision_score(y, s)))
    else:
        assert math.isnan(ap)


# ------------------------------------------------------- is_non_learning ----
# prevalenza 0.37, margine 0.05 -> soglia = 0.37 * 1.05 = 0.3885

def test_non_learning_below_threshold_after_min_epochs():
    hist = [0.30, 0.35, 0.36, 0.37, 0.38]  # tutti <= 0.3885, len 5 >= min 5
    assert is_non_learning(hist, prevalence=0.37, min_epochs=5, margin=0.05) is True


def test_non_learning_false_if_any_above_threshold():
    hist = [0.30, 0.50, 0.36, 0.37, 0.38]
    assert is_non_learning(hist, prevalence=0.37, min_epochs=5, margin=0.05) is False


def test_non_learning_false_before_min_epochs():
    hist = [0.30, 0.30]
    assert is_non_learning(hist, prevalence=0.37, min_epochs=5, margin=0.05) is False


def test_non_learning_ignores_nan_in_history():
    hist = [float("nan"), 0.30, 0.31, 0.32, 0.33]
    assert is_non_learning(hist, prevalence=0.37, min_epochs=5, margin=0.05) is True


def test_non_learning_threshold_is_prevalence_not_zero():
    # un AP ~ prevalenza NON e' apprendimento (≠ MCC, dove ~0 = casuale).
    hist = [0.37, 0.37, 0.37, 0.37, 0.37]
    assert is_non_learning(hist, prevalence=0.37, min_epochs=5, margin=0.05) is True
    # mentre un AP nettamente sopra la prevalenza e' apprendimento
    hist2 = [0.37, 0.45, 0.55, 0.60, 0.62]
    assert is_non_learning(hist2, prevalence=0.37, min_epochs=5, margin=0.05) is False


@given(st.lists(st.floats(0, 1, allow_nan=False), min_size=5, max_size=40),
       st.floats(0.01, 0.9), st.floats(0, 0.2))
@settings(max_examples=200, deadline=None)
def test_non_learning_iff_max_le_threshold(hist, prevalence, margin):
    thr = prevalence * (1.0 + margin)
    expected = max(hist) <= thr  # len>=5, min_epochs=5
    assert is_non_learning(hist, prevalence=prevalence, min_epochs=5, margin=margin) is expected


# -------------------------------------------------------- aggregate_seeds ----

def test_aggregate_single_seed_equals_value():
    assert aggregate_seeds([0.8], k_std=1.0) == pytest.approx(0.8)


def test_aggregate_mean_minus_std():
    vals = [0.8, 0.7, 0.9]
    expected = float(np.mean(vals) - 1.0 * np.std(vals))  # ddof=0
    assert aggregate_seeds(vals, k_std=1.0) == pytest.approx(expected)


def test_aggregate_filters_nan():
    assert aggregate_seeds([0.8, float("nan"), 0.8], k_std=1.0) == pytest.approx(0.8)


def test_aggregate_empty_or_all_nan_is_nan():
    assert math.isnan(aggregate_seeds([], k_std=1.0))
    assert math.isnan(aggregate_seeds([float("nan")], k_std=1.0))


@given(st.lists(st.floats(0, 1, allow_nan=False), min_size=1, max_size=6),
       st.floats(0, 3))
@settings(max_examples=200, deadline=None)
def test_aggregate_never_exceeds_mean(vals, k):
    agg = aggregate_seeds(vals, k_std=k)
    assert agg <= float(np.mean(vals)) + 1e-9


# ------------------------------------------------------- is_valid_geometry ----

def test_geometry_valid_compression():
    assert is_valid_geometry(exp=96, mid=48, btl=8) is True


def test_geometry_invalid_when_btl_ge_mid():
    assert is_valid_geometry(exp=96, mid=8, btl=8) is False
    assert is_valid_geometry(exp=96, mid=8, btl=12) is False


def test_geometry_invalid_when_mid_ge_exp():
    assert is_valid_geometry(exp=48, mid=48, btl=8) is False
    assert is_valid_geometry(exp=48, mid=50, btl=8) is False


@given(st.integers(1, 300), st.integers(1, 300), st.integers(1, 300))
@settings(max_examples=300, deadline=None)
def test_geometry_iff_strict_chain(exp, mid, btl):
    assert is_valid_geometry(exp, mid, btl) == (btl < mid < exp)
