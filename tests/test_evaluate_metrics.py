"""Test delle metriche di valutazione (lib/dae/evaluate.py) usate dal LOAO:
binary_metrics_at_threshold e cohens_d. Forward deterministico → casi noti chiusi.
"""
import math

import numpy as np
import pytest

from lib.dae.evaluate import binary_metrics_at_threshold, cohens_d


def test_binary_metrics_perfect_separation():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    m = binary_metrics_at_threshold(y, s, 0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 0, 2, 0)
    assert m["recall"] == 1.0 and m["fpr"] == 0.0 and m["precision"] == 1.0
    assert m["mcc"] == pytest.approx(1.0)


def test_binary_metrics_one_false_positive():
    y = np.array([0, 0, 0, 1])
    s = np.array([0.6, 0.2, 0.1, 0.9])          # primo benigno sopra soglia → 1 FP
    m = binary_metrics_at_threshold(y, s, 0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 2, 0)
    assert m["fpr"] == pytest.approx(1 / 3)
    assert m["recall"] == 1.0


def test_binary_metrics_strict_greater_than():
    # y_pred = (score > threshold): uno score ESATTAMENTE a soglia NON è anomalo
    y = np.array([1, 1])
    s = np.array([0.5, 0.6])
    m = binary_metrics_at_threshold(y, s, 0.5)
    assert (m["tp"], m["fn"]) == (1, 1)


def test_binary_metrics_nan_on_single_class():
    # niente negativi → MCC NaN (non definito)
    y = np.array([1, 1, 1])
    s = np.array([0.1, 0.6, 0.9])
    m = binary_metrics_at_threshold(y, s, 0.5)
    assert math.isnan(m["mcc"])


def test_cohens_d_known_value():
    a = np.array([2.0, 4.0])                     # mean 3, var(ddof=1)=2
    b = np.array([0.0, 2.0])                     # mean 1, var(ddof=1)=2
    # pooled = sqrt((2+2)/2) = sqrt(2); d = (3-1)/sqrt(2) = sqrt(2)
    assert cohens_d(a, b) == pytest.approx(math.sqrt(2))


def test_cohens_d_nan_too_few():
    assert math.isnan(cohens_d(np.array([1.0]), np.array([0.0, 1.0])))


def test_cohens_d_nan_zero_pooled():
    assert math.isnan(cohens_d(np.array([1.0, 1.0]), np.array([1.0, 1.0])))


def test_cohens_d_sign():
    # a chiaramente maggiore di b → d positivo
    assert cohens_d(np.array([5.0, 6.0, 7.0]), np.array([0.0, 1.0, 2.0])) > 0
