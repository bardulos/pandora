"""Gate di chunk-invariance del percorso di deploy (2026-07-17).

DOMANDA: il risultato di un flusso dipende da quali ALTRI flussi stanno nel suo chunk?

Esito della diagnosi su 100.000 flussi reali del test CSE (`tools/wp10_chunk_invariance.py`,
`runs/wp10_bench/chunk_invariance_esiti.json`), che questo gate inchioda:

  * **Invarianza LOGICA: SI.** `csv_to_features` e' bit-exact a qualunque chunk. Nessun aggregato sul
    chunk, nessuna statistica adattiva: tutte le costanti di normalizzazione (`scaler_params.json`,
    `pa.npz`, `soglie.json`) sono caricate una volta in `load_weights`, fuori dal ciclo. E' questa la
    proprieta' che il gate protegge: se qualcuno introducesse una media/percentile calcolata sulle
    righe in ingresso, `test_csv_to_features_e_bit_exact_a_qualunque_chunk` fallirebbe subito.

  * **Invarianza BIT-EXACT del forward: NO, e non e' correggibile a costo ragionevole.** La
    divergenza nasce al primo matmul di `forward_dae` e si propaga a s_dae/s_pa/logit. Causa: la BLAS
    sceglie kernel e blocking in base a M, e la somma float32 non e' associativa. Misurato:
      - a M fisso il CONTENUTO dei vicini non conta (delta 0), ma la POSIZIONE si' (4,8e-07);
      - il risultato e' quindi funzione di (riga, M, posizione) -> fissare M non basta, e l'unica
        configurazione invariante e' chunk=1, che costa **73,8x** il throughput (927 vs 68.393 fl/s).
    Su 100k flussi **1 verdetto cambia** (Mod B, flusso 92.510: benigno a chunk=1, allarme a batch)
    = 0,001%, contro una soglia operativa di 0,5pp: tre ordini di grandezza sotto.

Percio' qui NON si asserisce l'uguaglianza bit-a-bit dei verdetti: sul campione da 690 righe sarebbe
verde, ma **per fortuna** — a 100k si rompe. Un test che passa per fortuna e' peggio di nessun test.
Si asserisce invece cio' che e' vero e strutturale: l'invarianza logica, e che il rumore numerico
resti dentro il limite misurato.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import pytest

import infer

_PKG = Path(__file__).resolve().parent.parent
_SAMPLE = _PKG.parent / "data" / "samples" / "cse_raw_diverse.csv"
def _trova_modello(nome):
    for sub in ("modelli/sperimentali", "modelli/produzione"):
        if (_PKG / sub / nome / "dae.npz").exists():
            return nome
    return None
_MODEL = _trova_modello("cse_e2e") or _trova_modello("cse") or "cse"
_HAS_W = _trova_modello(_MODEL) is not None

pytestmark = pytest.mark.skipif(not (_SAMPLE.exists() and _HAS_W),
                                reason="campione CSV o pesi reali non presenti")

# Limite del rumore numerico BLAS sul latente, misurato su 100k flussi reali (max 4,768e-06).
# Non e' una tolleranza di comodo: e' il tetto osservato, con margine 2x. Se lo si supera, non e'
# piu' il rumore noto — e' una regressione.
TETTO_RUMORE_Z = 1e-5


def _righe():
    with open(_SAMPLE, newline="") as f:
        return list(csv.DictReader(f))


def _a_chunk(rows, w, chunk):
    """Percorso di deploy (identico a _process_rows), spezzato in chunk da `chunk` righe."""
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
    """IL GATE. Il preprocessing non deve dipendere dal chunk: e' l'unico stadio dove una dipendenza
    sarebbe LOGICA (un aggregato) e quindi un difetto vero. Bit-exact, nessuna tolleranza."""
    rows = _righe()
    w = infer.load_weights(infer.WEIGHTS_DIR, _MODEL, mode=mode)
    batch = _a_chunk(rows, w, len(rows))
    spezzato = _a_chunk(rows, w, chunk)
    assert np.array_equal(spezzato["X"], batch["X"]), (
        f"csv_to_features dipende dal chunk (chunk={chunk}): e' una dipendenza LOGICA "
        f"(aggregato/statistica adattiva sulle righe in ingresso), non rumore BLAS — v. la docstring")


@pytest.mark.parametrize("mode", ["A", "B"])
def test_nessuna_soglia_si_ricalcola_dal_chunk(mode):
    """Controprova strutturale dell'invarianza logica: i parametri di fusione sono gli STESSI oggetti
    a ogni chunk perche' vengono da soglie.json, caricati una volta. Se un domani qualcuno li
    ricalibrasse sui dati in arrivo, il flusso di un cliente dipenderebbe dai suoi vicini."""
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
    """Il forward NON e' bit-exact al variare del chunk (BLAS, v. docstring): qui si prova che il
    rumore resta l'ordine di grandezza noto. Un salto sopra il tetto significherebbe che non e' piu'
    il rumore documentato ma una regressione — per esempio un cambio di dtype o di algebra."""
    rows = _righe()
    w = infer.load_weights(infer.WEIGHTS_DIR, _MODEL, mode=mode)
    batch = _a_chunk(rows, w, len(rows))
    spezzato = _a_chunk(rows, w, chunk)
    d = np.abs(spezzato["z"].astype(np.float64) - batch["z"].astype(np.float64)).max()
    assert d <= TETTO_RUMORE_Z, (
        f"il latente diverge di {d:.3e} fra chunk={chunk} e batch, sopra il tetto misurato "
        f"{TETTO_RUMORE_Z:.0e}: non e' il rumore BLAS noto")


def test_il_forward_dipende_da_M_e_dalla_posizione_non_dai_vicini():
    """Inchioda la CAUSA, non solo il sintomo — cosi' la prossima sessione non ri-litiga la diagnosi.
    Se un giorno questo test fallisse perche' tutto e' diventato bit-exact, la causa sara' cambiata
    (BLAS/numpy/dtype) e la scelta di non correggere andra' ridiscussa."""
    rows = _righe()
    w = infer.load_weights(infer.WEIGHTS_DIR, _MODEL, mode="A")
    X = infer.csv_to_features(rows, w["feature_order"], w["scaler_params"], w["log_features"])
    M = min(256, len(X))

    z_pos0 = infer.forward_dae(X[:M], w)[0][0]
    # (a) stessa riga, stessa posizione, stesso M, VICINI diversi -> identico
    alt = X[:M].copy()
    alt[1:] = X[M:2 * M - 1] if len(X) >= 2 * M - 1 else alt[1:][::-1]
    assert np.array_equal(z_pos0, infer.forward_dae(alt, w)[0][0]), \
        "il contenuto dei vicini influenza il risultato: sarebbe una riduzione cross-riga, non BLAS"
    # (b) stessa riga, M=1 -> DIVERSO dal batch (e' il rumore BLAS documentato)
    assert not np.array_equal(z_pos0, infer.forward_dae(X[:1], w)[0][0]), \
        "il forward risulta ora invariante a M: la diagnosi del 2026-07-17 non vale piu', ridiscutere"
