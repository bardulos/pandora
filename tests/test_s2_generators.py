"""Generatori di pseudo-anomalie (lib/secondo_stadio/generators.py): self-swap escluso,
radial scala SOLO la parte residua, precondizioni n>=2, determinismo a parita' di rng,
dtype float32, frazione radiale ~ delta (Hypothesis)."""
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lib.secondo_stadio import constants as C
from lib.secondo_stadio.generators import (generate_fakes, generate_fakes_typed,
                                           make_radial, make_swap)


def _pool(n, seed=0):
    rng = np.random.default_rng(seed)
    Zs = rng.normal(size=(n, C.Z_DIM)).astype(np.float32)
    Rw = rng.normal(size=(n, C.R_DIM)).astype(np.float32)
    return Zs, Rw


def test_swap_never_self():
    Zs, Rw = _pool(2)
    rng = np.random.default_rng(0)
    for _ in range(50):  # con n=2 il rejection sampling e' sollecitato al massimo
        phi = make_swap(0, Zs, Rw, rng)
        np.testing.assert_array_equal(phi[:C.Z_DIM], Zs[0])
        np.testing.assert_array_equal(phi[C.Z_DIM:], Rw[1])  # j != 0 -> unico candidato


def test_radial_scales_only_residual_part():
    Zs, Rw = _pool(4)
    rng = np.random.default_rng(1)
    phi = make_radial(2, Zs, Rw, rng, 1.5, 1.5)  # alpha degenere = 1.5 esatto
    np.testing.assert_array_equal(phi[:C.Z_DIM], Zs[2])
    np.testing.assert_allclose(phi[C.Z_DIM:], 1.5 * Rw[2], rtol=1e-6)


def test_preconditions_n_lt_2_raise():
    Zs, Rw = _pool(1)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        make_swap(0, Zs, Rw, rng)
    with pytest.raises(ValueError):
        generate_fakes_typed(Zs, Rw, rng, 0.5, 1.0, 2.0)


def test_deterministic_given_rng():
    Zs, Rw = _pool(64)
    a = generate_fakes(Zs, Rw, np.random.default_rng(7), 0.5, 1.2, 3.0)
    b = generate_fakes(Zs, Rw, np.random.default_rng(7), 0.5, 1.2, 3.0)
    np.testing.assert_array_equal(a, b)
    assert a.dtype == np.float32


def test_delta_extremes():
    Zs, Rw = _pool(32)
    _, is_r0 = generate_fakes_typed(Zs, Rw, np.random.default_rng(3), 0.0, 1.0, 2.0)
    _, is_r1 = generate_fakes_typed(Zs, Rw, np.random.default_rng(3), 1.0, 1.0, 2.0)
    assert not is_r0.any()   # delta=0 -> tutte swap
    assert is_r1.all()       # delta=1 -> tutte radial


@given(st.floats(0.0, 1.0))
@settings(max_examples=30, deadline=None)
def test_radial_fraction_tracks_delta(delta):
    Zs, Rw = _pool(400, seed=11)
    _, is_radial = generate_fakes_typed(Zs, Rw, np.random.default_rng(5),
                                        delta, 1.0, 2.0)
    assert abs(is_radial.mean() - delta) < 0.08  # binomiale n=400
