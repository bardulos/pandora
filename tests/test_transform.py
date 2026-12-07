"""PT1/PT3 — scaler non_zero_only, z-score, clip e troncamento del transform."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays, array_shapes

from lib.preprocessing.transform import (fit_scaler, count_out_of_range,
                                         compute_skewness, detect_negative_values)


# ---- fit_scaler: feature normale vs sdoppiata (non_zero_only) ----

def test_fit_scaler_normal_uses_all_values():
    df = pd.DataFrame({"x": [0.0, 0.0, 2.0, 4.0]})
    params = fit_scaler(df, ["x"], split_features={})
    assert params["x"]["non_zero_only"] is False
    assert params["x"]["mean"] == pytest.approx(np.mean([0.0, 0.0, 2.0, 4.0]))
    assert params["x"]["std"] == pytest.approx(np.std([0.0, 0.0, 2.0, 4.0]))  # ddof=0


def test_fit_scaler_split_excludes_zeros():
    df = pd.DataFrame({"MAX_TTL": [0.0, 0.0, 10.0, 20.0, 30.0]})
    params = fit_scaler(df, ["MAX_TTL"], split_features={"MAX_TTL": "has_ttl"})
    assert params["MAX_TTL"]["non_zero_only"] is True
    nz = np.array([10.0, 20.0, 30.0])
    assert params["MAX_TTL"]["mean"] == pytest.approx(nz.mean())
    assert params["MAX_TTL"]["std"] == pytest.approx(nz.std())  # ddof=0


def test_fit_scaler_raises_on_constant():
    df = pd.DataFrame({"x": [3.0, 3.0, 3.0]})
    with pytest.raises(ValueError):
        fit_scaler(df, ["x"], split_features={})


def test_fit_scaler_raises_on_all_zero_split():
    df = pd.DataFrame({"MAX_TTL": [0.0, 0.0, 0.0]})
    with pytest.raises(ValueError):
        fit_scaler(df, ["MAX_TTL"], split_features={"MAX_TTL": "has_ttl"})


def test_split_feature_zero_maps_to_minus_mu_over_sigma():
    """FPR-49: per una feature sdoppiata, uno ZERO in ingresso DEVE mappare a (0-mu_nz)/sigma_nz
    (uno z-score negativo), NON restare 0. mu/sigma sono fittati sui soli non-zero; lo stage
    applica la z-score a TUTTE le righe, zeri inclusi, e la flag companion (has_ttl) marca lo zero.
    """
    train = pd.DataFrame({"MAX_TTL": [10.0, 20.0, 30.0]})  # solo non-zero per il fit
    params = fit_scaler(train, ["MAX_TTL"], split_features={"MAX_TTL": "has_ttl"})
    mu, sd = params["MAX_TTL"]["mean"], params["MAX_TTL"]["std"]
    assert mu == pytest.approx(20.0)  # media dei soli non-zero
    # apply (come lo stage) su un vettore che include zeri
    x = pd.Series([0.0, 10.0, 0.0], dtype=np.float64)
    z = ((x - mu) / sd).astype(np.float32)
    expected_zero = np.float32((0.0 - mu) / sd)
    assert z.iloc[0] == pytest.approx(expected_zero)   # lo zero -> (0-mu)/sigma
    assert z.iloc[0] != np.float32(0.0)                # NON resta zero
    assert z.iloc[0] < 0.0                             # mu_nz>0 => z(0) negativo


# ---- z-score apply + clip (logica dello stage, riprodotta su piccolo df) ----

def test_zscore_apply_and_clip():
    df = pd.DataFrame({"x": [0.0, 1.0, 2.0, 1000.0]})
    params = fit_scaler(pd.DataFrame({"x": [0.0, 1.0, 2.0]}), ["x"], split_features={})
    mu, sd = params["x"]["mean"], params["x"]["std"]
    z = ((df["x"].astype(np.float64) - mu) / sd).astype(np.float32)
    n_out = count_out_of_range(z.to_numpy(), -10.0, 10.0)
    assert n_out == 1  # il 1000 sfora
    clipped = z.clip(-10.0, 10.0)
    assert clipped.max() <= 10.0 and clipped.min() >= -10.0


def test_count_out_of_range_basic():
    arr = np.array([[-11.0, 0.0, 5.0], [10.0, 20.0, -3.0]])
    assert count_out_of_range(arr, -10.0, 10.0) == 2  # -11 e 20


def test_detect_negative_values():
    df = pd.DataFrame({"a": [0.0, 1.0, -2.0], "b": [1.0, 2.0, 3.0]})
    neg = detect_negative_values(df, ["a", "b"])
    assert neg == {"a": 1}


# ---- property test Hypothesis (dominio: continue non-negative, no NaN/inf) ----

_finite_nonneg = st.floats(min_value=0.0, max_value=1e6,
                           allow_nan=False, allow_infinity=False, width=64)


@settings(max_examples=60, deadline=None)
@given(arrays(np.float64, st.integers(min_value=3, max_value=50), elements=_finite_nonneg))
def test_fit_scaler_split_matches_nonzero_numpy(vals):
    nz = vals[vals != 0]
    df = pd.DataFrame({"MAX_TTL": vals})
    if len(nz) == 0 or np.std(nz) == 0.0:
        with pytest.raises(ValueError):
            fit_scaler(df, ["MAX_TTL"], split_features={"MAX_TTL": "has_ttl"})
    else:
        params = fit_scaler(df, ["MAX_TTL"], split_features={"MAX_TTL": "has_ttl"})
        assert params["MAX_TTL"]["mean"] == pytest.approx(float(nz.mean()), rel=1e-9, abs=1e-9)
        assert params["MAX_TTL"]["std"] == pytest.approx(float(nz.std()), rel=1e-9, abs=1e-9)


@settings(max_examples=40, deadline=None)
@given(arrays(np.float64, array_shapes(min_dims=2, max_dims=2, min_side=1, max_side=20),
              elements=st.floats(-50, 50, allow_nan=False, allow_infinity=False)))
def test_count_out_of_range_matches_boolean_mask(arr):
    expected = int(((arr < -10.0) | (arr > 10.0)).sum())
    assert count_out_of_range(arr, -10.0, 10.0) == expected


@settings(max_examples=80, deadline=None)
@given(arrays(np.float64, st.integers(1, 60),
              elements=st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False)),
       st.floats(-100, 100), st.floats(-100, 100))
def test_fuzz_count_out_of_range_random_bounds(vals, x, y):
    lo, hi = (x, y) if x <= y else (y, x)
    c = count_out_of_range(vals, lo, hi)
    assert c == int(((vals < lo) | (vals > hi)).sum())
    assert 0 <= c <= vals.size


@settings(max_examples=60, deadline=None)
@given(arrays(np.float64, st.integers(1, 50),
              elements=st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False)))
def test_fuzz_detect_negative_values(vals):
    df = pd.DataFrame({"x": vals})
    out = detect_negative_values(df, ["x"])
    n_neg = int((vals < 0).sum())
    assert out == ({"x": n_neg} if n_neg > 0 else {})
