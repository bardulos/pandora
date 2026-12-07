"""Test WP-4 — lib/secondo_stadio/synth_objective.py (generazione, copertura, forward, rp)."""
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lib.secondo_stadio.constants import PHI_DIM, Z_DIM
from lib.secondo_stadio.synth_objective import (
    ap_metric,
    benign_self_quantiles,
    coverage_metrics,
    coverage_objective,
    generate_synth,
    min_dist_chunked,
    mlp_logits,
    resolving_power,
)

R_DIM = PHI_DIM - Z_DIM


def _pool(n=200, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, Z_DIM)).astype(np.float32)
    R = rng.normal(size=(n, R_DIM)).astype(np.float32)
    return Z, R


def _nn_idx(Z, k=8):
    d2 = np.square(Z[:, None, :] - Z[None, :, :]).sum(axis=2)
    np.fill_diagonal(d2, np.inf)
    return np.argsort(d2, axis=1)[:, :k].astype(np.int32)


# ---------------------------------------------------------------- generate_synth
def test_generate_forme_dtype_determinismo():
    Z, R = _pool()
    a = generate_synth(Z, R, None, np.random.default_rng(5), 0.3, 1.5, 3.0, 0, 500)
    b = generate_synth(Z, R, None, np.random.default_rng(5), 0.3, 1.5, 3.0, 0, 500)
    assert a.shape == (500, PHI_DIM)
    assert a.dtype == np.float32
    assert np.array_equal(a, b)          # stesso rng → dataset identico (rigenerabilità)


def test_generate_delta_zero_solo_swap_delta_uno_solo_radial():
    Z, R = _pool()
    rng = np.random.default_rng(1)
    swap = generate_synth(Z, R, None, rng, 0.0, 1.5, 3.0, 0, 300)
    # solo swap: la parte z è un benigno reale, la parte r appartiene a un ALTRO benigno
    for row in swap[:20]:
        zi = np.flatnonzero((Z == row[:Z_DIM]).all(axis=1))
        assert len(zi) == 1
        rj = np.flatnonzero((R == row[Z_DIM:]).all(axis=1))
        assert len(rj) == 1
        assert zi[0] != rj[0]            # mai self-swap
    radial = generate_synth(Z, R, None, np.random.default_rng(2), 1.0, 2.0, 2.0, 0, 300)
    # solo radial con alpha fisso 2: r = 2*r_i della STESSA riga di z
    for row in radial[:20]:
        zi = np.flatnonzero((Z == row[:Z_DIM]).all(axis=1))
        assert len(zi) == 1
        assert np.allclose(row[Z_DIM:], 2.0 * R[zi[0]], atol=1e-5)


def test_generate_localita_swap_partner_fra_i_vicini():
    Z, R = _pool(n=100)
    nn = _nn_idx(Z, k=8)
    out = generate_synth(Z, R, nn, np.random.default_rng(3), 0.0, 1.5, 3.0, 4, 200)
    for row in out[:30]:
        i = int(np.flatnonzero((Z == row[:Z_DIM]).all(axis=1))[0])
        j = int(np.flatnonzero((R == row[Z_DIM:]).all(axis=1))[0])
        assert j in nn[i, :4]            # partner solo fra i primi 4 vicini
        assert j != i


@settings(max_examples=60, deadline=None)
@given(st.floats(min_value=0.0, max_value=1.0), st.integers(min_value=0, max_value=10_000))
def test_fuzz_frazione_radiale_vicina_a_delta(delta, seed):
    Z, R = _pool(n=50, seed=1)
    out = generate_synth(Z, R, None, np.random.default_rng(seed), delta, 5.0, 9.0, 0, 2000)
    # radial con alpha>=5 su r non nullo → la parte r NON coincide mai con un r del pool
    r_part = out[:, Z_DIM:]
    is_swap = np.zeros(len(out), dtype=bool)
    for k in range(len(out)):
        is_swap[k] = (np.abs(R - r_part[k]).max(axis=1) < 1e-6).any()
    frac_radial = 1.0 - is_swap.mean()
    assert abs(frac_radial - delta) < 0.06


def test_generate_input_invalidi():
    Z, R = _pool(n=10)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        generate_synth(Z[:1], R[:1], None, rng, 0.5, 1.0, 2.0, 0, 10)   # pool troppo piccolo
    with pytest.raises(ValueError):
        generate_synth(Z, R, None, rng, 1.5, 1.0, 2.0, 0, 10)           # delta fuori range
    with pytest.raises(ValueError):
        generate_synth(Z, R, None, rng, 0.5, 2.0, 1.0, 0, 10)           # alpha_hi < alpha_lo
    with pytest.raises(ValueError):
        generate_synth(Z, R, None, rng, 0.5, 1.0, 2.0, 4, 10)           # località senza nn_idx


# ---------------------------------------------------------------- distanze
def test_min_dist_uguale_al_brute_force():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(37, 9)).astype(np.float32)
    ref = rng.normal(size=(53, 9)).astype(np.float32)
    brute = np.empty(len(x))
    for k in range(len(x)):
        brute[k] = np.sqrt(np.square(ref - x[k]).sum(axis=1)).min()
    got = min_dist_chunked(x, ref, chunk=10)
    assert np.allclose(got, brute, atol=1e-4)


def test_min_dist_exclude_self_positiva():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 5)).astype(np.float32)
    d = min_dist_chunked(x, x, chunk=16, exclude_self=True)
    assert (d > 0).all()                 # senza il self la distanza minima è > 0
    d0 = min_dist_chunked(x, x, chunk=16, exclude_self=False)
    # il self dà d=0 a meno della cancellazione float32 in |x|^2 - 2x·ref + |ref|^2 (~1e-3)
    assert (d0 < 1e-2).all()


@settings(max_examples=40, deadline=None)
@given(st.integers(min_value=1, max_value=40), st.integers(min_value=2, max_value=40),
       st.integers(min_value=1, max_value=17), st.integers(min_value=0, max_value=10_000))
def test_fuzz_min_dist_chunk_invariante(nx, nref, chunk, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(nx, 4)).astype(np.float32)
    ref = rng.normal(size=(nref, 4)).astype(np.float32)
    a = min_dist_chunked(x, ref, chunk=chunk)
    b = min_dist_chunked(x, ref, chunk=1000)
    assert np.allclose(a, b, atol=1e-4)  # il chunking non cambia il risultato


def test_benign_self_quantiles_ordinati():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(300, 12)).astype(np.float32)
    q50, q99 = benign_self_quantiles(ref, chunk=64)
    assert 0 < q50 <= q99


# ---------------------------------------------------------------- copertura
def test_coverage_pseudo_dentro_il_supporto():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(500, PHI_DIM)).astype(np.float32)
    q50, q99 = benign_self_quantiles(ref)
    m = coverage_metrics(ref + 1e-4, ref, q50, q99)   # pseudo ≈ benigni → tutte dentro
    assert m["frac_inside"] > 0.95
    assert abs(m["frac_inside"] + m["frac_shell"] + m["frac_far"] - 1.0) < 1e-9


def test_coverage_pseudo_lontane():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(500, PHI_DIM)).astype(np.float32)
    q50, q99 = benign_self_quantiles(ref)
    m = coverage_metrics(ref + 1000.0, ref, q50, q99)
    assert m["frac_far"] > 0.95
    assert m["dir_pr"] >= 0.99           # direzioni ~identiche: PR ~ 1


def test_coverage_objective_premia_la_shell():
    base = {"frac_inside": 0.0, "frac_shell": 0.0, "frac_far": 1.0, "dir_pr": 1.0}
    shell = dict(base, frac_shell=0.8, frac_far=0.2)
    inside = dict(base, frac_inside=0.8, frac_far=0.2)
    assert coverage_objective(shell) > coverage_objective(base) > coverage_objective(inside)


# ---------------------------------------------------------------- forward + rp
def test_mlp_logits_manuale():
    w0 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float32)
    b0 = np.array([0.0, 0.5], dtype=np.float32)
    w1 = np.array([[2.0], [1.0]], dtype=np.float32)
    b1 = np.array([-1.0], dtype=np.float32)
    x = np.array([[3.0, 2.0]], dtype=np.float32)
    # hidden: relu([3, -1.5]) = [3, 0] → logit = 3*2 + 0*1 - 1 = 5
    got = mlp_logits(x, [(w0, b0), (w1, b1)])
    assert np.allclose(got, [5.0])


def test_ap_metric_separazione_perfetta_e_nulla():
    ben = np.array([-5.0, -4.0, -3.0])
    pseudo = np.array([3.0, 4.0, 5.0])
    assert ap_metric(ben, pseudo) == 1.0
    assert 0.3 < ap_metric(pseudo, ben) < 0.6     # invertiti: AP ~ prevalenza


def test_resolving_power():
    aps = {"a": 0.90, "b": 0.80, "c": 0.70}
    rp_alto = resolving_power(aps, {"a": 0.001, "b": 0.001, "c": 0.001})
    rp_basso = resolving_power(aps, {"a": 0.5, "b": 0.5, "c": 0.5})
    assert rp_alto > 50
    assert rp_basso < 1
    assert resolving_power({"a": 0.5, "b": 0.5}, {"a": 0.0, "b": 0.0}) == 0.0
