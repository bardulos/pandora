"""Gate del percorso batch MONOPROCESSO (streaming a chunk).

L'inferenza e' a thread Python singolo: run_batch legge il CSV a chunk via _iter_chunks (streaming,
mai l'intero file in RAM) e li elabora uno alla volta; il parallelismo e' interno alle matmul (BLAS).
Qui si prova che: (1) la sorgente dei chunk e' uno streaming che riproduce le righe, (2) lettura ed
elaborazione si alternano (non si legge tutto il file prima di elaborare), (3) due run identiche
danno lo stesso output (determinismo).
"""
import argparse
import csv
import inspect
from pathlib import Path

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


def _args(**kw):
    d = dict(chunk_size=64, batch=str(_SAMPLE), test=False, mode="A",
             model=_MODEL, sigma_k=3.0, alert_log=None, live=False, iface=None)
    d.update(kw)
    return argparse.Namespace(**d)


def _senza_timestamp(path):
    return [ln.split(" ", 2)[-1] for ln in Path(path).read_text().splitlines()]


def test_iter_chunks_e_uno_streaming_non_una_lista():
    assert inspect.isgeneratorfunction(infer._iter_chunks)
    assert not hasattr(infer, "_read_chunks"), "il vecchio lettore eager non deve resuscitare"


def test_iter_chunks_riproduce_la_sequenza_di_righe_del_csv():
    with infer._open_csv(str(_SAMPLE)) as f:
        atteso = list(csv.DictReader(f))
    chunks = list(infer._iter_chunks(str(_SAMPLE), 64))
    assert [len(c) for c in chunks][:-1] == [64] * (len(chunks) - 1)   # solo la coda e' corta
    assert sum(len(c) for c in chunks) == len(atteso)
    assert [r for c in chunks for r in c] == atteso                    # stesse righe, stesso ordine


def test_iter_windows_taglie_dal_campione_totale_esatto_e_riciclo():
    """Bench a finestre VARIABILI: le taglie vengono da NPROBE_WINDOW_SAMPLE (in ciclo), il totale dei
    flussi emessi e' esattamente `target` (ultima finestra troncata), il CSV base si ricicla se esaurito."""
    with infer._open_csv(str(_SAMPLE)) as f:
        n_rows = sum(1 for _ in csv.DictReader(f))
    target = 3 * n_rows + 137                                  # forza il riciclo del CSV base
    wins = list(infer._iter_windows(str(_SAMPLE), target))
    assert sum(len(w) for w in wins) == target                # totale esatto
    sizes = infer.NPROBE_WINDOW_SAMPLE
    piene = [len(w) for w in wins[:-1]]                        # tutte tranne l'ultima sono a taglia piena
    assert piene == [sizes[i % len(sizes)] for i in range(len(piene))]   # taglie dal campione, in ordine
    assert len(wins) >= 2


def test_metriche_test_deterministiche_fra_due_run(capsys):
    """--test su due run identiche deve dare lo stesso dict di metriche."""
    w = infer.load_weights(infer.WEIGHTS_DIR, _MODEL, mode="A")
    res1 = infer.run_batch(_args(test=True), w)
    capsys.readouterr()
    res2 = infer.run_batch(_args(test=True), w)
    capsys.readouterr()
    assert res1 == res2


def test_alert_deterministici_fra_due_run(tmp_path, capsys):
    """Due run identiche devono dare lo stesso file di alert (contenuto e ordine)."""
    w = infer.load_weights(infer.WEIGHTS_DIR, _MODEL, mode="A")
    a, b = tmp_path / "a.log", tmp_path / "b.log"
    infer.run_batch(_args(alert_log=str(a)), w)
    infer.run_batch(_args(alert_log=str(b)), w)
    capsys.readouterr()
    assert _senza_timestamp(a) == _senza_timestamp(b)


def test_lettura_ed_elaborazione_si_alternano(monkeypatch, capsys):
    """Streaming: nel percorso monoprocesso ogni chunk letto viene elaborato PRIMA di leggere il
    successivo. Discriminante vs un lettore eager (che leggerebbe tutto il file prima di elaborare):
    la prima elaborazione avviene dopo UNA sola lettura, e read/proc si alternano 1:1."""
    w = infer.load_weights(infer.WEIGHTS_DIR, _MODEL, mode="A")
    eventi = []
    iter_orig, proc_orig = infer._iter_chunks, infer._process_rows

    def spia_iter(path, chunk_size):
        for c in iter_orig(path, chunk_size):
            eventi.append("read")
            yield c

    def spia_proc(*a, **k):
        eventi.append("proc")
        return proc_orig(*a, **k)

    monkeypatch.setattr(infer, "_iter_chunks", spia_iter)
    monkeypatch.setattr(infer, "_process_rows", spia_proc)
    infer.run_batch(_args(test=True, chunk_size=16), w)
    capsys.readouterr()

    n_chunk = eventi.count("read")
    assert n_chunk > 1, "campione troppo piccolo perche' il test discrimini"
    assert eventi.index("proc") == 1, "la prima elaborazione deve seguire la prima (e unica) lettura"
    assert eventi[:4] == ["read", "proc", "read", "proc"], "lettura ed elaborazione si alternano 1:1"
