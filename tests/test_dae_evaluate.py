"""Test delle funzioni pure di scoring (lib/dae/evaluate.py): punteggio di anomalia
MSE sulle sole binarie e formula chiusa del conteggio parametri."""
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lib.dae.evaluate import compute_n_params, mse_binary_score


def test_mse_binary_score_uses_only_binaries():
    # n_cont=2 (ignorate), n_bin=3
    x = np.array([[0, 0, 0, 0, 0]], dtype=np.float32)
    yhat = np.array([[9, 9, 1, 0, 1]], dtype=np.float32)  # continue diverse: NON contano
    s = mse_binary_score(yhat, x, n_cont=2, n_bin=3)
    assert s.shape == (1,)
    assert s[0] == pytest.approx(2.0 / 3.0)  # mean(1,0,1)


def test_mse_binary_score_zero_when_reconstruction_exact():
    x = np.random.RandomState(0).rand(5, 91).astype(np.float32)
    s = mse_binary_score(x, x, n_cont=34, n_bin=57)
    assert s.dtype == np.float32
    assert np.allclose(s, 0.0)


def test_compute_n_params_matches_explicit_formula():
    n = compute_n_params(exp=96, mid=48, btl=8, n_features=91)
    expected = ((91 + 1) * 96 + (96 + 1) * 48 + (48 + 1) * 8
                + (8 + 1) * 48 + (48 + 1) * 96 + (96 + 1) * 91)
    assert n == expected


@given(st.integers(40, 224), st.integers(20, 80), st.integers(6, 12))
@settings(max_examples=100, deadline=None)
def test_compute_n_params_monotone_in_exp(exp, mid, btl):
    n1 = compute_n_params(exp=exp, mid=mid, btl=btl, n_features=91)
    n2 = compute_n_params(exp=exp + 1, mid=mid, btl=btl, n_features=91)
    assert n2 > n1
