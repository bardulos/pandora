"""Chunk-invariance gate of the deploy path (2026-07-17).

QUESTION: does the result for a flow depend on which OTHER flows are in its chunk?

Outcome of the diagnosis on 100,000 real flows of the CSE test set (`tools/wp10_chunk_invariance.py`,
`runs/wp10_bench/chunk_invariance_esiti.json`), which this gate pins down:

  * **LOGICAL invariance: YES.** `csv_to_features` is bit-exact for any chunk. No aggregate over the
    chunk, no adaptive statistic: all the normalisation constants (`scaler_params.json`,
    `pa.npz`, `thresholds.json`) are loaded once in `load_weights`, outside the loop. This is the
    property the gate protects: if someone introduced a mean/percentile computed on the
    incoming rows, `test_csv_to_features_e_bit_exact_a_qualunque_chunk` would fail at once.

  * **BIT-EXACT invariance of the forward pass: NO, and it cannot be fixed at a reasonable cost.** The
    divergence starts at the first matmul of `forward_dae` and propagates to s_dae/s_pa/logit. Cause: BLAS
    picks kernels and blocking based on M, and float32 summation is not associative. Measured:
      - at fixed M the CONTENT of the neighbours does not matter (delta 0), but the POSITION does (4.8e-07);
      - the result is therefore a function of (row, M, position) -> fixing M is not enough, and the only
        invariant configuration is chunk=1, which costs **73.8x** the throughput (927 vs 68,393 fl/s).
    Over 100k flows **1 verdict changes** (Mod B, flow 92,510: benign at chunk=1, alarm in batch)
    = 0.001%, against an operating threshold of 0.5pp: three orders of magnitude below.

Hence here we do NOT assert the bit-for-bit equality of the verdicts: on the 690-row sample it would be
green, but **by luck** — at 100k it breaks. A test that passes by luck is worse than no test.
We assert instead what is true and structural: the logical invariance, and that the numerical noise
stays within the measured limit.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import pytest

import infer

_PKG = Path(__file__).resolve().parent.parent
_SAMPLE = _PKG / "data" / "samples" / "cse_raw_diverse.csv"
def _trova_modello(nome):
    for sub in ("models/experimental", "models/production"):
        if (_PKG / sub / nome / "dae.npz").exists():
            return nome
    return None
_MODEL = _trova_modello("cse_e2e") or _trova_modello("cse") or "cse"
_HAS_W = _trova_modello(_MODEL) is not None

pytestmark = pytest.mark.skipif(not (_SAMPLE.exists() and _HAS_W),
                                reason="campione CSV o pesi reali non presenti")

# Limit of the BLAS numerical noise on the latent, measured on 100k real flows (max 4.768e-06).
# It is not a convenient tolerance: it is the observed ceiling, with a 2x margin. If it is exceeded, it is
# no longer the known noise — it is a regression.
TETTO_RUMORE_Z = 1e-5


def _righe():
    with open(_SAMPLE, newline="") as f:
        return list(csv.DictReader(f))


def _a_chunk(rows, w, chunk):
    """Deploy path (identical to _process_rows), split into chunks of `chunk` rows."""
    acc = {"X": [], "z": [], "s_dae": [], "logit": [], "anomaly": []}
    for i in range(0, len(rows), chunk):
        b = rows[i:i + chunk]
        X = infer.csv_to_features(b, w["feature_order"], w["scaler_params"], w["log_features"])
        z, Y_hat = infer.forward_dae(X, w)
        s_dae, _s_pa, logit = infer.compute_scores_fused(X, Y_hat, z, w)
        anomaly = infer.apply_fusion(w["fusion_params"], s_dae, logit)
        for k, v in (("X", X), ("z", z), ("s_dae", s_dae), ("logit", logit), ("anomaly", anomaly)):
            acc[k].append(np.atleast_1d(v))
    return {k: np.concatenate(v, axis=0) for k, v in acc.items()}


@pytest.mark.parametrize("mode", ["A", "B"])
@pytest.mark.parametrize("chunk", [1, 7, 64])
def test_csv_to_features_e_bit_exact_a_qualunque_chunk(mode, chunk):
    """THE GATE. Preprocessing must not depend on the chunk: it is the only stage where a dependency
    would be LOGICAL (an aggregate) and therefore a real defect. Bit-exact, no tolerance."""
    rows = _righe()
    w = infer.load_weights(infer.WEIGHTS_DIR, _MODEL, mode=mode)
    batch = _a_chunk(rows, w, len(rows))
    spezzato = _a_chunk(rows, w, chunk)
    assert np.array_equal(spezzato["X"], batch["X"]), (
        f"csv_to_features dipende dal chunk (chunk={chunk}): e' una dipendenza LOGICA "
        f"(aggregato/statistica adattiva sulle righe in ingresso), non rumore BLAS — v. la docstring")


@pytest.mark.parametrize("mode", ["A", "B"])
def test_nessuna_soglia_si_ricalcola_dal_chunk(mode):
    """Structural counter-check of the logical invariance: the fusion parameters are the SAME objects
    at every chunk because they come from thresholds.json, loaded once. If one day someone
    recalibrated them on the incoming data, a client's flow would depend on its neighbours."""
    w = infer.load_weights(infer.WEIGHTS_DIR, _MODEL, mode=mode)
    p = w["fusion_params"]
    rows = _righe()
    prima = (p["mu"].copy(), p["sd"].copy(), p["tau_z"], p["theta_z"])
    _a_chunk(rows, w, 7)
    dopo = (p["mu"], p["sd"], p["tau_z"], p["theta_z"])
    assert np.array_equal(prima[0], dopo[0]) and np.array_equal(prima[1], dopo[1])
    assert prima[2] == dopo[2] and prima[3] == dopo[3]


@pytest.mark.parametrize("mode", ["A", "B"])
@pytest.mark.parametrize("chunk", [1, 64])
def test_il_rumore_del_forward_resta_dentro_il_tetto_misurato(mode, chunk):
    """The forward pass is NOT bit-exact as the chunk varies (BLAS, see docstring): here we prove that
    the noise stays at the known order of magnitude. A jump above the ceiling would mean it is no longer
    the documented noise but a regression — for example a change of dtype or algebra."""
    rows = _righe()
    w = infer.load_weights(infer.WEIGHTS_DIR, _MODEL, mode=mode)
    batch = _a_chunk(rows, w, len(rows))
    spezzato = _a_chunk(rows, w, chunk)
    d = np.abs(spezzato["z"].astype(np.float64) - batch["z"].astype(np.float64)).max()
    assert d <= TETTO_RUMORE_Z, (
        f"il latente diverge di {d:.3e} fra chunk={chunk} e batch, sopra il tetto misurato "
        f"{TETTO_RUMORE_Z:.0e}: non e' il rumore BLAS noto")


def test_il_forward_dipende_da_M_e_dalla_posizione_non_dai_vicini():
    """Pins down the CAUSE, not just the symptom — so the next session does not re-argue the diagnosis.
    If one day this test failed because everything became bit-exact, the cause will have changed
    (BLAS/numpy/dtype) and the choice not to fix it will have to be reconsidered."""
    rows = _righe()
    w = infer.load_weights(infer.WEIGHTS_DIR, _MODEL, mode="A")
    X = infer.csv_to_features(rows, w["feature_order"], w["scaler_params"], w["log_features"])
    M = min(256, len(X))

    z_pos0 = infer.forward_dae(X[:M], w)[0][0]
    # (a) same row, same position, same M, different NEIGHBOURS -> identical
    alt = X[:M].copy()
    alt[1:] = X[M:2 * M - 1] if len(X) >= 2 * M - 1 else alt[1:][::-1]
    assert np.array_equal(z_pos0, infer.forward_dae(alt, w)[0][0]), \
        "il contenuto dei vicini influenza il risultato: sarebbe una riduzione cross-riga, non BLAS"
    # (b) same row, M=1 -> DIFFERENT from the batch (it is the documented BLAS noise)
    assert not np.array_equal(z_pos0, infer.forward_dae(X[:1], w)[0][0]), \
        "il forward risulta ora invariante a M: la diagnosi del 2026-07-17 non vale piu', ridiscutere"
