"""Gate of the SINGLE-PROCESS batch path (chunked streaming).

Inference runs on a single Python thread: run_batch reads the CSV in chunks via _iter_chunks (streaming,
never the whole file in RAM) and processes them one at a time; the parallelism is inside the matmuls (BLAS).
Here we prove that: (1) the chunk source is a stream that reproduces the rows, (2) reading and
processing alternate (the whole file is not read before processing), (3) two identical runs
give the same output (determinism).
"""
import argparse
import csv
import inspect
from pathlib import Path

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
    assert [len(c) for c in chunks][:-1] == [64] * (len(chunks) - 1)   # only the tail is short
    assert sum(len(c) for c in chunks) == len(atteso)
    assert [r for c in chunks for r in c] == atteso                    # same rows, same order


def test_iter_windows_taglie_dal_campione_totale_esatto_e_riciclo():
    """VARIABLE-window bench: the sizes come from NPROBE_WINDOW_SAMPLE (cyclically), the total of the
    flows emitted is exactly `target` (last window truncated), the base CSV is recycled when exhausted."""
    with infer._open_csv(str(_SAMPLE)) as f:
        n_rows = sum(1 for _ in csv.DictReader(f))
    target = 3 * n_rows + 137                                  # forces recycling of the base CSV
    wins = list(infer._iter_windows(str(_SAMPLE), target))
    assert sum(len(w) for w in wins) == target                # exact total
    sizes = infer.NPROBE_WINDOW_SAMPLE
    piene = [len(w) for w in wins[:-1]]                        # all but the last one are full size
    assert piene == [sizes[i % len(sizes)] for i in range(len(piene))]   # sizes from the sample, in order
    assert len(wins) >= 2


def test_metriche_test_deterministiche_fra_due_run(capsys):
    """--test on two identical runs must give the same metrics dict."""
    w = infer.load_weights(infer.WEIGHTS_DIR, _MODEL, mode="A")
    res1 = infer.run_batch(_args(test=True), w)
    capsys.readouterr()
    res2 = infer.run_batch(_args(test=True), w)
    capsys.readouterr()
    assert res1 == res2


def test_alert_deterministici_fra_due_run(tmp_path, capsys):
    """Two identical runs must give the same alert file (content and order)."""
    w = infer.load_weights(infer.WEIGHTS_DIR, _MODEL, mode="A")
    a, b = tmp_path / "a.log", tmp_path / "b.log"
    infer.run_batch(_args(alert_log=str(a)), w)
    infer.run_batch(_args(alert_log=str(b)), w)
    capsys.readouterr()
    assert _senza_timestamp(a) == _senza_timestamp(b)


def test_lettura_ed_elaborazione_si_alternano(monkeypatch, capsys):
    """Streaming: in the single-process path every chunk read is processed BEFORE reading the
    next one. Discriminates against an eager reader (which would read the whole file before processing):
    the first processing happens after ONE single read, and read/proc alternate 1:1."""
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
