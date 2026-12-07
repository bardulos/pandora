"""Gate dei fix di memoria del retrain (mandato memoria 2026-07-16).

Ogni fix e' di classe BIT-EXACT — salvo i forward batchati dello Step B, a equivalenza
numerica (allclose atol=1e-5: la GEMM R@L cambia ordine di somma col blocco M) — e qui si prova
che il percorso fixato riproduce quello precedente (oracoli riscritti in-linea nei test, non
importati da train.py), non solo che gira.
I test puri (gather/labels/guardia dtype) girano senza TensorFlow; quelli marcati `slow` caricano TF.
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

_W = Path(__file__).resolve().parent.parent / "modelli" / "produzione" / "cse"
_BENIGN = Path(__file__).resolve().parent.parent.parent / "runs/wp_e2e_cse/benign_1755k.npy"


# ---- F4': gather_permuted / labels_permuted == concat(...)[p] (percorso precedente) ----

def _oracolo_concat(A, B, p, a_index=None):
    """Percorso PRE-fix: materializza il concat e poi lo permuta."""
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
    """Ramo hardening: A_eff = phi_grad[aug_idx] con indici RIPETUTI (FP minati x K)."""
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
    assert ott.dtype == atteso.dtype == np.float64      # dtype invariato rispetto al pre-fix
    assert np.array_equal(ott, atteso)


def test_f4_gather_permuted_non_materializza_il_concat(monkeypatch):
    """Guardia strutturale: il percorso F4' non deve chiamare np.concatenate sulle matrici phi."""
    rng = np.random.default_rng(3)
    A = rng.standard_normal((64, 107), dtype=np.float32)
    B = rng.standard_normal((64, 107), dtype=np.float32)
    p = rng.permutation(128)

    def _boom(*a, **k):
        raise AssertionError("gather_permuted non deve materializzare il concat")

    monkeypatch.setattr(np, "concatenate", _boom)
    train.gather_permuted(A, B, p)


# ---- A3: _pa_take_batch (batch residenti del PA) == righe di gather_permuted (whole-array) ----
# Il training PA a batch (A3, Step A RAM) NON materializza piu' l'array (2N,107): costruisce ogni batch
# indicizzando gli array residenti phi_grad/pseudo. Qui si prova che l'indicizzazione a batch e'
# BIT-IDENTICA al percorso whole-array che sostituisce (gather_permuted + labels_permuted). La
# differenza d'ORDINE di training (idx una volta vs .fit(shuffle=True) doppio shuffle) e' equivalenza
# statistica, coperta da Gate 1 — NON da questo invariante puro.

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
        assert Xb.dtype == np.float32 and yb.dtype == np.float64        # dtype invariati vs whole-array
        assert len(Xb) == len(yb) == min(batch, len(idx) - i)
        Xb_all.append(Xb)
        yb_all.append(yb)
    assert np.array_equal(np.concatenate(Xb_all, axis=0), train.gather_permuted(A, B, idx))
    assert np.array_equal(np.concatenate(yb_all), train.labels_permuted(idx, n_a))


def test_a3_pa_take_batch_con_aug_index():
    """Ramo hardening: a_index con indici RIPETUTI (FP minati xK) -> stessa equivalenza col
    gather_permuted(..., a_index=aug_idx) whole-array."""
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


# ---- F1: guardia dtype dell'ingest ----

def test_f1_memmap_non_copiato_se_float32(tmp_path):
    """Il percorso canonico (.npy float32) non deve copiare: subsample_rows resta un no-op e
    l'array in ingresso e' ancora il memmap (page-cache condivisa fra i processi)."""
    p = tmp_path / "b.npy"
    np.save(p, np.zeros((100, 91), dtype=np.float32))
    X = np.load(p, mmap_mode="r")
    assert X.dtype == np.float32
    assert isinstance(X, np.memmap)
    assert train.subsample_rows(X, 0) is X                  # nessun cap -> nessuna copia
    assert train.subsample_rows(X, 100) is X                # n <= max_rows -> nessuna copia


def test_ingest_csv_a_chunk_non_carica_tutti_i_dict():
    """Il percorso --dataset (deploy reale via main.py) NON deve materializzare l'INTERA lista di dict
    del DictReader (~2,7 KB/riga -> ~15 GB a 3M righe: la causa dell'OOM prima del fix 2026-07-19).
    Guardia strutturale: l'ingest e' a CHUNK (INGEST_CHUNK) e concatena gli array di feature. Il gate
    vero e' il canary (RSS ~4 GB, tutte le righe); qui si inchioda solo che non riappaia il full-load."""
    src = Path(train.__file__).read_text()
    ramo_dataset = src.split("elif args.dataset:")[1].split("    else:")[0]
    assert "list(csv.DictReader" not in ramo_dataset, "il percorso CSV ricarica l'INTERA lista di dict (OOM)"
    assert "INGEST_CHUNK" in ramo_dataset, "l'ingest CSV --dataset non e' a chunk"


def test_f1_guardia_dtype_converte_e_avvisa(tmp_path, capsys):
    """Input non-float32: la guardia converte esplicitamente (e lo dice)."""
    src = Path(__file__).resolve().parent.parent / "modelli" / "produzione" / "cse"
    if not (src / "feature_order.json").exists():
        pytest.skip("pesi canonici non presenti")
    b = tmp_path / "b64.npy"
    np.save(b, np.zeros((120_000, 91), dtype=np.float64))   # sopra SIZE_BLOCK, sotto SIZE_WARN
    out = tmp_path / "out"
    out.mkdir()
    r = subprocess.run([sys.executable, str(Path(train.__file__)), "--benign-npy", str(b),
                        "--out-dir", str(out), "--max-rows", "0", "--dae-only", "--max-epochs-dae", "1",
                        "--weights-src", str(src)],
                       capture_output=True, text=True, timeout=900)
    assert "!= float32" in r.stdout, r.stdout[-2000:]
    assert "conversione" in r.stdout


# ---- F3 / F5: gate bit-exact contro il percorso pre-fix (richiedono TF + pesi reali) ----

@pytest.mark.slow
@pytest.mark.skipif(not (_W / "dae.npz").exists() or not _BENIGN.exists(),
                    reason="pesi/dati reali non presenti")
def test_f3_compute_phi_bit_exact_vs_prefix():
    """compute_phi in-place == percorso precedente (Yhat/X/R come array f64 distinti)."""
    X = np.ascontiguousarray(np.load(_BENIGN, mmap_mode="r")[:20_000])
    model, encoder = train.dae_npz_to_keras(dict(np.load(_W / "dae.npz")))
    pa = dict(np.load(_W / "pa.npz"))
    mu_R, L, mu_z, sigma_z = pa["mu_R"], pa["W"], pa["mu_z"], pa["sigma_z"]

    # oracolo = codice pre-fix, verbatim
    z = encoder(X, training=False).numpy().astype(np.float64)
    Yhat = model(X, training=False).numpy().astype(np.float64)
    R = Yhat - X.astype(np.float64)
    z_s = ((z - mu_z) / np.maximum(sigma_z, 1e-8)).astype(np.float32)
    r_w = ((R - mu_R) @ L).astype(np.float32)
    atteso = np.concatenate([z_s, r_w], axis=1)

    ott = train.compute_phi(model, encoder, X, mu_R, L, mu_z, sigma_z)
    assert ott.dtype == atteso.dtype == np.float32
    assert np.array_equal(ott, atteso)


# ---- Step B: forward batchati (equivalenza numerica, mandato RAM 2026-07-19/20) ----
# _forward_chunked / sdae_score_chunked / compute_phi processano ora le righe a BLOCCHI di FWD_CHUNK
# per contenere l'arena TF (il forward intero sui 2,41M di righe del gradiente saturava la RAM:
# VmHWM 13,6 GiB). Su TF/BLAS reale il forward Dense NON e' bit-identico al forward intero (kernel
# oneDNN M-dipendenti, TF 2.21 ignora gli env di threading -> Delta~1e-6 su phi): e' EQUIVALENZA
# NUMERICA, validata a valle da Gate 1. Qui la LOGICA di partizionamento (ordine righe, confini,
# placement z_s|r_w) si prova BIT-EXACT con un modello-stub numpy M-INDIPENDENTE — l'unica sorgente
# di non-bit-exactness reale e' la BLAS del forward TF, assente nello stub. La non-bit-exactness reale
# su TF (equivalenza solo numerica) e' provata a parte dal test slow su pesi veri con chunk<n.

class _Tensorish:
    """Wrapper TF-like: espone .numpy() come i tensori restituiti da un model Keras."""
    def __init__(self, a):
        self._a = a

    def numpy(self):
        return self._a


class _StubModel:
    """Modello TF-like: __call__(X, training=False) -> oggetto con .numpy(). Mappa lineare
    riga-indipendente calcolata con einsum(optimize=False) — loop C, NIENTE BLAS, quindi
    M-INDIPENDENTE e bit-exact sotto row-chunking: isola la logica di partizionamento dal rumore
    BLAS del forward TF reale (l'unica cosa che qui NON vogliamo simulare)."""
    def __init__(self, in_dim, out_dim, seed=0):
        rng = np.random.default_rng(seed)
        self.W = rng.standard_normal((in_dim, out_dim)).astype(np.float32)
        self.b = rng.standard_normal(out_dim).astype(np.float32)

    def __call__(self, X, training=False):
        Y = np.einsum("ij,jk->ik", np.asarray(X, np.float32), self.W, optimize=False)
        return _Tensorish((Y + self.b).astype(np.float32))


def _phi_whole(model, encoder, X, mu_R, L, mu_z, sigma_z):
    """Oracolo whole-array (percorso pre-batching), ritorna (z_s, r_w, phi)."""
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
    """Logica di _forward_chunked: chunked == whole BIT-EXACT (stub M-indipendente). Copre
    chunk<n (piu' blocchi + coda), chunk==n, chunk>n (blocco unico), chunk==1, chunk|n esatto."""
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
    """sdae_score_chunked == mse_binary_score(model(X), X) whole (stub M-indipendente): il MSE per
    blocco sulle 57 binarie e' per-riga, quindi bit-exact contro il forward intero."""
    rng = np.random.default_rng(n + chunk)
    X = rng.standard_normal((n, 91)).astype(np.float32)
    m = _StubModel(91, 91, seed=n)
    atteso = train.mse_binary_score(m(X).numpy(), X)
    ott = train.sdae_score_chunked(m, X, chunk=chunk)
    assert ott.dtype == np.float32 and ott.shape == (n,)
    assert np.array_equal(ott, atteso)


@pytest.mark.parametrize("n,chunk", [(1000, 128), (1000, 100_000), (777, 100), (1, 4), (500, 1), (513, 256)])
def test_stepb_compute_phi_chunked_split_e_equivalenza(n, chunk):
    """compute_phi a blocchi: forma (n,107)/dtype f32, placement z_s|r_w corretto (nessuno scambio
    di righe) ed equivalenza numerica col whole-array. Bit-exact sulle z_s (elementwise); r_w passa
    per la GEMM R@L (M-dipendente multi-thread) -> allclose atol=1e-5, che e' gia' 6 ordini sotto le
    tolleranze operative del Gate 1 (MCC_bal +-0,01)."""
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
    assert np.array_equal(ott[:, :16], z_s)                      # z_s: percorso elementwise, bit-exact
    assert np.allclose(ott[:, 16:], r_w, rtol=0, atol=1e-5)      # r_w: GEMM per blocco, equiv. numerica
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
    """Su TF/BLAS REALE, compute_phi a piu' blocchi (chunk<n forzato) NON e' bit-identico al
    whole-array (kernel oneDNN M-dipendenti) ma vi e' NUMERICAMENTE equivalente: Delta << tolleranza
    operativa. Dimostra sul dato vero la premessa dell'Opzione A (equivalenza numerica, non bit-exact)."""
    X = np.ascontiguousarray(np.load(_BENIGN, mmap_mode="r")[:20_000])
    model, encoder = train.dae_npz_to_keras(dict(np.load(_W / "dae.npz")))
    pa = dict(np.load(_W / "pa.npz"))
    mu_R, L, mu_z, sigma_z = pa["mu_R"], pa["W"], pa["mu_z"], pa["sigma_z"]

    phi_whole = train.compute_phi(model, encoder, X, mu_R, L, mu_z, sigma_z, chunk=100_000)  # blocco unico
    phi_chunk = train.compute_phi(model, encoder, X, mu_R, L, mu_z, sigma_z, chunk=7_000)    # 3 blocchi
    dmax = float(np.abs(phi_whole.astype(np.float64) - phi_chunk.astype(np.float64)).max())
    assert phi_chunk.shape == phi_whole.shape == (20_000, 107)
    assert dmax < 1e-3, f"Delta multi-chunk {dmax:.3e} oltre la soglia di equivalenza numerica"


# ---- residui in posto al passo 3 (risparmio ~500 MB, bit-identico) ----

def test_residui_in_posto_bit_identici():
    """Il passo 3 calcola i residui IN POSTO (`Yhat -= X`) invece di `Yhat - X.astype(float64)`,
    che materializzava due array interi in piu'. La sostituzione e' lecita solo se e' BIT-identica:
    lo e' perche' ogni float32 e' esattamente rappresentabile in float64, quindi la promozione
    elemento-per-elemento della sottrazione in posto non introduce alcun arrotondamento."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((5_000, 91)).astype(np.float32)
    Yhat = rng.standard_normal((5_000, 91)).astype(np.float64)
    atteso = Yhat - X.astype(np.float64)          # percorso precedente
    in_posto = Yhat.copy()
    in_posto -= X                                  # percorso attuale
    assert in_posto.dtype == np.float64
    assert np.array_equal(in_posto, atteso), "residui in posto NON bit-identici"


@given(st.integers(min_value=1, max_value=400), st.integers(min_value=1, max_value=91))
@settings(max_examples=40, deadline=None)
def test_fuzz_residui_in_posto_sempre_bit_identici(n, d):
    """Property test: su forme e valori arbitrari (inclusi estremi di float32) la sottrazione in
    posto resta bit-identica alla differenza con promozione esplicita."""
    rng = np.random.default_rng(n * 1000 + d)
    X = (rng.standard_normal((n, d)) * rng.choice([1e-8, 1.0, 1e8])).astype(np.float32)
    Yhat = (rng.standard_normal((n, d)) * rng.choice([1e-8, 1.0, 1e8])).astype(np.float64)
    atteso = Yhat - X.astype(np.float64)
    in_posto = Yhat.copy()
    in_posto -= X
    assert np.array_equal(in_posto, atteso)
