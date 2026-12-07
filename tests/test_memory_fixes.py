"""Gate of the retrain memory fixes (memory mandate 2026-07-16).

Every fix is of the BIT-EXACT class — except the batched forwards of Step B, which are numerically
equivalent (allclose atol=1e-5: the R@L GEMM changes the summation order with the block M) — and here we prove
that the fixed path reproduces the previous one (oracles rewritten inline in the tests, not
imported from train.py), not just that it runs.
The pure tests (gather/labels/dtype guard) run without TensorFlow; those marked `slow` load TF.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import train

_W = Path(__file__).resolve().parent.parent / "models" / "production" / "cse"
_BENIGN = Path(__file__).resolve().parent.parent / "runs/wp_e2e_cse/benign_1755k.npy"


# ---- F4': gather_permuted / labels_permuted == concat(...)[p] (previous path) ----

def _oracolo_concat(A, B, p, a_index=None):
    """PRE-fix path: materialise the concat and then permute it."""
    A_eff = A if a_index is None else A[a_index]
    return np.concatenate([A_eff, B], axis=0)[p]


@pytest.mark.parametrize("n_a,n_b,chunk", [(1000, 1000, 262_144), (1000, 1000, 128), (777, 313, 100),
                                           (1, 1, 4), (500, 3, 64)])
def test_f4_gather_permuted_bit_exact(n_a, n_b, chunk):
    rng = np.random.default_rng(0)
    A = rng.standard_normal((n_a, 107), dtype=np.float32)
    B = rng.standard_normal((n_b, 107), dtype=np.float32)
    p = rng.permutation(n_a + n_b)
    out = train.gather_permuted(A, B, p, chunk=chunk)
    assert out.dtype == np.float32
    assert np.array_equal(out, _oracolo_concat(A, B, p))


def test_f4_gather_permuted_con_aug_index_bit_exact():
    """Hardening branch: A_eff = phi_grad[aug_idx] with REPEATED indices (mined FPs x K)."""
    rng = np.random.default_rng(1)
    A = rng.standard_normal((500, 107), dtype=np.float32)
    B = rng.standard_normal((500, 107), dtype=np.float32)
    pool = rng.choice(500, 20, replace=False)
    aug_idx = np.concatenate([np.arange(500), np.repeat(pool, 4)])
    p = rng.permutation(len(aug_idx) + len(B))
    out = train.gather_permuted(A, B, p, a_index=aug_idx, chunk=64)
    assert np.array_equal(out, _oracolo_concat(A, B, p, a_index=aug_idx))


@pytest.mark.parametrize("n_a,n_b", [(1000, 1000), (777, 313), (1, 5)])
def test_f4_labels_permuted_bit_exact(n_a, n_b):
    p = np.random.default_rng(2).permutation(n_a + n_b)
    atteso = np.concatenate([np.zeros(n_a), np.ones(n_b)])[p]
    ott = train.labels_permuted(p, n_a)
    assert ott.dtype == atteso.dtype == np.float64      # dtype unchanged compared with the pre-fix
    assert np.array_equal(ott, atteso)


def test_f4_gather_permuted_non_materializza_il_concat(monkeypatch):
    """Structural guard: the F4' path must not call np.concatenate on the phi matrices."""
    rng = np.random.default_rng(3)
    A = rng.standard_normal((64, 107), dtype=np.float32)
    B = rng.standard_normal((64, 107), dtype=np.float32)
    p = rng.permutation(128)

    def _boom(*a, **k):
        raise AssertionError("gather_permuted non deve materializzare il concat")

    monkeypatch.setattr(np, "concatenate", _boom)
    train.gather_permuted(A, B, p)


# ---- A3: _pa_take_batch (resident PA batches) == rows of gather_permuted (whole-array) ----
# The batched PA training (A3, Step A RAM) NO LONGER materialises the (2N,107) array: it builds every batch
# by indexing the resident arrays phi_grad/pseudo. Here we prove that batch indexing is
# BIT-IDENTICAL to the whole-array path it replaces (gather_permuted + labels_permuted). The
# difference in training ORDER (idx once vs .fit(shuffle=True) double shuffle) is a statistical
# equivalence, covered by Gate 1 — NOT by this pure invariant.

@pytest.mark.parametrize("n_a,n_b,batch", [(1000, 1000, 512), (1000, 1000, 128), (777, 313, 100),
                                           (1, 1, 4), (500, 3, 64), (2000, 2000, 999)])
def test_a3_pa_take_batch_ricostruisce_gather_permuted(n_a, n_b, batch):
    rng = np.random.default_rng(n_a + n_b)
    A = rng.standard_normal((n_a, 107), dtype=np.float32)
    B = rng.standard_normal((n_b, 107), dtype=np.float32)
    idx = rng.permutation(n_a + n_b)
    Xb_all, yb_all = [], []
    for i in range(0, len(idx), batch):
        Xb, yb = train._pa_take_batch(A, B, idx[i:i + batch], n_a)
        assert Xb.dtype == np.float32 and yb.dtype == np.float64        # dtypes unchanged vs whole-array
        assert len(Xb) == len(yb) == min(batch, len(idx) - i)
        Xb_all.append(Xb)
        yb_all.append(yb)
    assert np.array_equal(np.concatenate(Xb_all, axis=0), train.gather_permuted(A, B, idx))
    assert np.array_equal(np.concatenate(yb_all), train.labels_permuted(idx, n_a))


def test_a3_pa_take_batch_con_aug_index():
    """Hardening branch: a_index with REPEATED indices (mined FPs xK) -> same equivalence with the
    whole-array gather_permuted(..., a_index=aug_idx)."""
    rng = np.random.default_rng(7)
    A = rng.standard_normal((500, 107), dtype=np.float32)
    B = rng.standard_normal((500, 107), dtype=np.float32)
    pool = rng.choice(500, 20, replace=False)
    aug_idx = np.concatenate([np.arange(500), np.repeat(pool, 4)])
    pmt = rng.permutation(len(aug_idx) + len(B))
    n_a = len(aug_idx)
    Xb_all, yb_all = [], []
    for i in range(0, len(pmt), 128):
        Xb, yb = train._pa_take_batch(A, B, pmt[i:i + 128], n_a, a_index=aug_idx)
        Xb_all.append(Xb)
        yb_all.append(yb)
    assert np.array_equal(np.concatenate(Xb_all, axis=0), train.gather_permuted(A, B, pmt, a_index=aug_idx))
    assert np.array_equal(np.concatenate(yb_all), train.labels_permuted(pmt, n_a))


@settings(max_examples=60, deadline=None)
@given(n_a=st.integers(1, 300), n_b=st.integers(1, 300), batch=st.integers(1, 64), seed=st.integers(0, 10_000))
def test_fuzz_a3_pa_take_batch_equivale_al_whole_array(n_a, n_b, batch, seed):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n_a, 8), dtype=np.float32)
    B = rng.standard_normal((n_b, 8), dtype=np.float32)
    idx = rng.permutation(n_a + n_b)
    parts = [train._pa_take_batch(A, B, idx[i:i + batch], n_a) for i in range(0, len(idx), batch)]
    X = np.concatenate([p[0] for p in parts], axis=0)
    y = np.concatenate([p[1] for p in parts], axis=0)
    assert np.array_equal(X, train.gather_permuted(A, B, idx))
    assert np.array_equal(y, train.labels_permuted(idx, n_a))


# ---- F1: dtype guard of the ingest ----

def test_f1_memmap_non_copiato_se_float32(tmp_path):
    """The canonical path (float32 .npy) must not copy: subsample_rows stays a no-op and
    the input array is still the memmap (page cache shared among the processes)."""
    p = tmp_path / "b.npy"
    np.save(p, np.zeros((100, 91), dtype=np.float32))
    X = np.load(p, mmap_mode="r")
    assert X.dtype == np.float32
    assert isinstance(X, np.memmap)
    assert train.subsample_rows(X, 0) is X                  # no cap -> no copy
    assert train.subsample_rows(X, 100) is X                # n <= max_rows -> no copy


def test_ingest_csv_a_chunk_non_carica_tutti_i_dict():
    """The --dataset path (real deploy via main.py) must NOT materialise the WHOLE list of dicts
    of the DictReader (~2.7 KB/row -> ~15 GB at 3M rows: the cause of the OOM before the 2026-07-19 fix).
    Structural guard: the ingest is CHUNKED (INGEST_CHUNK) and concatenates the feature arrays. The real
    gate is the canary (RSS ~4 GB, all rows); here we only pin down that the full load does not come back."""
    src = Path(train.__file__).read_text()
    ramo_dataset = src.split("elif args.dataset:")[1].split("    else:")[0]
    assert "list(csv.DictReader" not in ramo_dataset, "il percorso CSV ricarica l'INTERA lista di dict (OOM)"
    assert "INGEST_CHUNK" in ramo_dataset, "l'ingest CSV --dataset non e' a chunk"


def test_f1_guardia_dtype_converte_e_avvisa(tmp_path, capsys):
    """Non-float32 input: the guard converts explicitly (and says so)."""
    src = Path(__file__).resolve().parent.parent / "models" / "production" / "cse"
    if not (src / "feature_order.json").exists():
        pytest.skip("pesi canonici non presenti")
    b = tmp_path / "b64.npy"
    np.save(b, np.zeros((120_000, 91), dtype=np.float64))   # above SIZE_BLOCK, below SIZE_WARN
    out = tmp_path / "out"
    out.mkdir()
    r = subprocess.run([sys.executable, str(Path(train.__file__)), "--benign-npy", str(b),
                        "--out-dir", str(out), "--max-rows", "0", "--dae-only", "--max-epochs-dae", "1",
                        "--weights-src", str(src)],
                       capture_output=True, text=True, timeout=900)
    assert "!= float32" in r.stdout, r.stdout[-2000:]
    assert "conversione" in r.stdout


# ---- F3 / F5: bit-exact gate against the pre-fix path (need TF + real weights) ----

@pytest.mark.slow
@pytest.mark.skipif(not (_W / "dae.npz").exists() or not _BENIGN.exists(),
                    reason="pesi/dati reali non presenti")
def test_f3_compute_phi_bit_exact_vs_prefix():
    """In-place compute_phi == previous path (Yhat/X/R as distinct f64 arrays)."""
    X = np.ascontiguousarray(np.load(_BENIGN, mmap_mode="r")[:20_000])
    model, encoder = train.dae_npz_to_keras(dict(np.load(_W / "dae.npz")))
    pa = dict(np.load(_W / "pa.npz"))
    mu_R, L, mu_z, sigma_z = pa["mu_R"], pa["W"], pa["mu_z"], pa["sigma_z"]

    # oracle = pre-fix code, verbatim
    z = encoder(X, training=False).numpy().astype(np.float64)
    Yhat = model(X, training=False).numpy().astype(np.float64)
    R = Yhat - X.astype(np.float64)
    z_s = ((z - mu_z) / np.maximum(sigma_z, 1e-8)).astype(np.float32)
    r_w = ((R - mu_R) @ L).astype(np.float32)
    atteso = np.concatenate([z_s, r_w], axis=1)

    ott = train.compute_phi(model, encoder, X, mu_R, L, mu_z, sigma_z)
    assert ott.dtype == atteso.dtype == np.float32
    assert np.array_equal(ott, atteso)


# ---- Step B: batched forwards (numerical equivalence, RAM mandate 2026-07-19/20) ----
# _forward_chunked / sdae_score_chunked / compute_phi now process the rows in BLOCKS of FWD_CHUNK
# to contain the TF arena (the whole forward on the 2.41M rows of the gradient pool saturated the RAM:
# VmHWM 13.6 GiB). On real TF/BLAS the Dense forward is NOT bit-identical to the whole forward (M-dependent
# oneDNN kernels, TF 2.21 ignores the threading env vars -> Delta~1e-6 on phi): it is a NUMERICAL
# EQUIVALENCE, validated downstream by Gate 1. Here the partitioning LOGIC (row order, boundaries,
# z_s|r_w placement) is proven BIT-EXACT with an M-INDEPENDENT numpy stub model — the only real source
# of non-bit-exactness is the BLAS of the TF forward, absent from the stub. The real non-bit-exactness
# on TF (numerical equivalence only) is proven separately by the slow test on real weights with chunk<n.

class _Tensorish:
    """TF-like wrapper: exposes .numpy() like the tensors returned by a Keras model."""
    def __init__(self, a):
        self._a = a

    def numpy(self):
        return self._a


class _StubModel:
    """TF-like model: __call__(X, training=False) -> object with .numpy(). Row-independent linear
    map computed with einsum(optimize=False) — C loop, NO BLAS, hence
    M-INDEPENDENT and bit-exact under row chunking: it isolates the partitioning logic from the BLAS
    noise of the real TF forward (the one thing we do NOT want to simulate here)."""
    def __init__(self, in_dim, out_dim, seed=0):
        rng = np.random.default_rng(seed)
        self.W = rng.standard_normal((in_dim, out_dim)).astype(np.float32)
        self.b = rng.standard_normal(out_dim).astype(np.float32)

    def __call__(self, X, training=False):
        Y = np.einsum("ij,jk->ik", np.asarray(X, np.float32), self.W, optimize=False)
        return _Tensorish((Y + self.b).astype(np.float32))


def _phi_whole(model, encoder, X, mu_R, L, mu_z, sigma_z):
    """Whole-array oracle (pre-batching path), returns (z_s, r_w, phi)."""
    z = encoder(X, training=False).numpy().astype(np.float64)
    Yhat = model(X, training=False).numpy().astype(np.float64)
    R = Yhat - X.astype(np.float64)
    z_s = ((z - mu_z) / np.maximum(sigma_z, 1e-8)).astype(np.float32)
    r_w = ((R - mu_R) @ L).astype(np.float32)
    return z_s, r_w, np.concatenate([z_s, r_w], axis=1)


@pytest.mark.parametrize("n,chunk,in_dim,out_dim", [
    (1000, 128, 91, 57), (1000, 100_000, 91, 16), (1000, 1000, 91, 34),
    (777, 100, 91, 57), (1, 4, 91, 16), (250, 1, 8, 3), (500, 500, 8, 8), (513, 256, 91, 57)])
def test_stepb_forward_chunked_ordine_e_confini_bit_exact(n, chunk, in_dim, out_dim):
    """Logic of _forward_chunked: chunked == whole BIT-EXACT (M-independent stub). Covers
    chunk<n (several blocks + tail), chunk==n, chunk>n (single block), chunk==1, chunk dividing n exactly."""
    rng = np.random.default_rng(n + chunk + out_dim)
    X = rng.standard_normal((n, in_dim)).astype(np.float32)
    m = _StubModel(in_dim, out_dim, seed=n)
    whole = m(X).numpy()
    ott = train._forward_chunked(m, X, chunk=chunk)
    assert ott.dtype == np.float32 and ott.shape == (n, out_dim)
    assert np.array_equal(ott, whole)


@settings(max_examples=80, deadline=None)
@given(n=st.integers(1, 400), chunk=st.integers(1, 400), in_dim=st.integers(1, 12),
       out_dim=st.integers(1, 12), seed=st.integers(0, 10_000))
def test_fuzz_stepb_forward_chunked(n, chunk, in_dim, out_dim, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, in_dim)).astype(np.float32)
    m = _StubModel(in_dim, out_dim, seed=seed)
    assert np.array_equal(train._forward_chunked(m, X, chunk=chunk), m(X).numpy())


@pytest.mark.parametrize("n,chunk", [(1000, 128), (1000, 100_000), (777, 100), (1, 4), (500, 1), (513, 256)])
def test_stepb_sdae_score_chunked_bit_exact(n, chunk):
    """sdae_score_chunked == whole mse_binary_score(model(X), X) (M-independent stub): the per-block MSE
    on the 57 binaries is per-row, hence bit-exact against the whole forward."""
    rng = np.random.default_rng(n + chunk)
    X = rng.standard_normal((n, 91)).astype(np.float32)
    m = _StubModel(91, 91, seed=n)
    atteso = train.mse_binary_score(m(X).numpy(), X)
    ott = train.sdae_score_chunked(m, X, chunk=chunk)
    assert ott.dtype == np.float32 and ott.shape == (n,)
    assert np.array_equal(ott, atteso)


@pytest.mark.parametrize("n,chunk", [(1000, 128), (1000, 100_000), (777, 100), (1, 4), (500, 1), (513, 256)])
def test_stepb_compute_phi_chunked_split_e_equivalenza(n, chunk):
    """Block-wise compute_phi: shape (n,107)/dtype f32, correct z_s|r_w placement (no swap
    of rows) and numerical equivalence with the whole array. Bit-exact on z_s (elementwise); r_w goes
    through the R@L GEMM (M-dependent, multi-threaded) -> allclose atol=1e-5, already 6 orders below the
    operating tolerances of Gate 1 (MCC_bal +-0.01)."""
    rng = np.random.default_rng(n * 3 + chunk)
    X = rng.standard_normal((n, 91)).astype(np.float32)
    model = _StubModel(91, 91, seed=1)
    encoder = _StubModel(91, 16, seed=2)
    mu_R = rng.standard_normal(91)
    L = rng.standard_normal((91, 91))
    mu_z = rng.standard_normal(16)
    sigma_z = np.abs(rng.standard_normal(16)) + 0.5
    z_s, r_w, atteso = _phi_whole(model, encoder, X, mu_R, L, mu_z, sigma_z)
    ott = train.compute_phi(model, encoder, X, mu_R, L, mu_z, sigma_z, chunk=chunk)
    assert ott.dtype == np.float32 and ott.shape == (n, 107)
    assert np.array_equal(ott[:, :16], z_s)                      # z_s: elementwise path, bit-exact
    assert np.allclose(ott[:, 16:], r_w, rtol=0, atol=1e-5)      # r_w: per-block GEMM, numerical equiv.
    assert np.allclose(ott, atteso, rtol=0, atol=1e-5)


@settings(max_examples=40, deadline=None)
@given(n=st.integers(1, 250), chunk=st.integers(1, 250), seed=st.integers(0, 10_000))
def test_fuzz_stepb_compute_phi_chunked(n, chunk, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 91)).astype(np.float32)
    model = _StubModel(91, 91, seed=seed)
    encoder = _StubModel(91, 16, seed=seed + 1)
    mu_R = rng.standard_normal(91)
    L = rng.standard_normal((91, 91))
    mu_z = rng.standard_normal(16)
    sigma_z = np.abs(rng.standard_normal(16)) + 0.5
    _, _, atteso = _phi_whole(model, encoder, X, mu_R, L, mu_z, sigma_z)
    ott = train.compute_phi(model, encoder, X, mu_R, L, mu_z, sigma_z, chunk=chunk)
    assert ott.shape == (n, 107)
    assert np.allclose(ott, atteso, rtol=0, atol=1e-5)


@pytest.mark.slow
@pytest.mark.skipif(not (_W / "dae.npz").exists() or not _BENIGN.exists(),
                    reason="pesi/dati reali non presenti")
def test_stepb_compute_phi_multichunk_equivalenza_numerica_su_pesi_veri():
    """On REAL TF/BLAS, compute_phi over several blocks (forced chunk<n) is NOT bit-identical to the
    whole array (M-dependent oneDNN kernels) but NUMERICALLY equivalent to it: Delta << operating
    tolerance. It proves on real data the premise of Option A (numerical equivalence, not bit-exact)."""
    X = np.ascontiguousarray(np.load(_BENIGN, mmap_mode="r")[:20_000])
    model, encoder = train.dae_npz_to_keras(dict(np.load(_W / "dae.npz")))
    pa = dict(np.load(_W / "pa.npz"))
    mu_R, L, mu_z, sigma_z = pa["mu_R"], pa["W"], pa["mu_z"], pa["sigma_z"]

    phi_whole = train.compute_phi(model, encoder, X, mu_R, L, mu_z, sigma_z, chunk=100_000)  # single block
    phi_chunk = train.compute_phi(model, encoder, X, mu_R, L, mu_z, sigma_z, chunk=7_000)    # 3 blocks
    dmax = float(np.abs(phi_whole.astype(np.float64) - phi_chunk.astype(np.float64)).max())
    assert phi_chunk.shape == phi_whole.shape == (20_000, 107)
    assert dmax < 1e-3, f"Delta multi-chunk {dmax:.3e} oltre la soglia di equivalenza numerica"


# ---- in-place residuals at step 3 (saves ~500 MB, bit-identical) ----

def test_residui_in_posto_bit_identici():
    """Step 3 computes the residuals IN PLACE (`Yhat -= X`) instead of `Yhat - X.astype(float64)`,
    which materialised two more whole arrays. The substitution is legitimate only if it is BIT-identical:
    it is, because every float32 is exactly representable in float64, so the element-wise
    promotion of the in-place subtraction introduces no rounding."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((5_000, 91)).astype(np.float32)
    Yhat = rng.standard_normal((5_000, 91)).astype(np.float64)
    atteso = Yhat - X.astype(np.float64)          # previous path
    in_posto = Yhat.copy()
    in_posto -= X                                  # current path
    assert in_posto.dtype == np.float64
    assert np.array_equal(in_posto, atteso), "residui in posto NON bit-identici"


@given(st.integers(min_value=1, max_value=400), st.integers(min_value=1, max_value=91))
@settings(max_examples=40, deadline=None)
def test_fuzz_residui_in_posto_sempre_bit_identici(n, d):
    """Property test: on arbitrary shapes and values (float32 extremes included) the in-place
    subtraction stays bit-identical to the difference with explicit promotion."""
    rng = np.random.default_rng(n * 1000 + d)
    X = (rng.standard_normal((n, d)) * rng.choice([1e-8, 1.0, 1e8])).astype(np.float32)
    Yhat = (rng.standard_normal((n, d)) * rng.choice([1e-8, 1.0, 1e8])).astype(np.float64)
    atteso = Yhat - X.astype(np.float64)
    in_posto = Yhat.copy()
    in_posto -= X
    assert np.array_equal(in_posto, atteso)
