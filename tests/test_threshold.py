"""Test di lib/dae/threshold.py — soglia di anomalia tau (p99 benigni val).

Forward deterministico: tau = percentile (1 - FPR_TARGET) degli score benigni. Si verifica
contro numpy e per monotonia in fpr_target.
"""
import numpy as np
import pytest

from lib.dae import constants as C
from lib.dae.threshold import compute_threshold


def test_compute_threshold_matches_numpy_percentile():
    err = np.arange(1000, dtype=float)
    assert compute_threshold(err, fpr_target=0.01) == pytest.approx(np.percentile(err, 99))


def test_compute_threshold_default_is_fpr_target():
    err = np.linspace(0.0, 1.0, 10001)
    assert compute_threshold(err) == pytest.approx(np.percentile(err, 100 * (1 - C.FPR_TARGET)))


def test_compute_threshold_monotone_in_fpr():
    # FPR più alto -> soglia più bassa (si accetta più traffico come anomalo)
    err = np.arange(100, dtype=float)
    assert compute_threshold(err, 0.05) < compute_threshold(err, 0.01)


def test_compute_threshold_returns_float():
    assert isinstance(compute_threshold(np.zeros(10)), float)
