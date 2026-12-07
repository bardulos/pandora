"""Gate of the per-step latency breakdown (WP-10, 2026-07-17).

The package had half-done instrumentation: `@timed` decorated only `emit_alerts`, `--bench` was
not registered in argparse and `_TIMINGS` was never read — while the consumer (plot_bench.py)
was already ready and declared its contract in STEP_ORDER. Here we prove that the system is complete
and, above all, that **switching it on costs nothing to those who do not**: with --bench off the
decorator is the identity (property described in the report, chapter 4, zero-cost timing), so the
deploy path stays the same as before — not "almost", literally the same function object.
"""
import ast
import json
import subprocess
import sys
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

# The 5 timeable steps + the aggregate, in the order declared by plot_bench.py.
_STEP_FUNZIONI = ["csv_to_features", "forward_dae", "compute_scores_fused", "apply_fusion",
                  "emit_alerts"]


# ---- zero cost at deploy: the decorator is resolved at import time ----

def test_timed_e_la_funzione_identita_senza_bench(monkeypatch):
    """The deploy gate: without --bench in argv, timed does NOT wrap — it returns the SAME
    object. No wrapper, no boolean test per call, no cost."""
    monkeypatch.setattr(sys, "argv", ["infer.py", "--test", "--model", "cse"])

    def f(x):
        return x * 2

    assert infer.timed(f) is f
    assert infer.timed_total(f) is f


def test_timed_avvolge_solo_con_bench(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["infer.py", "--batch", "x.csv", "--bench"])

    def f(x):
        return x * 2

    g = infer.timed(f)
    assert g is not f
    assert g.__name__ == "f"          # functools.wraps preserved
    assert g(21) == 42                # and the result is not altered


def test_i_moduli_decorati_sono_intatti_sotto_pytest():
    """Counter-check of the property above: in this session (--bench absent from argv) the
    pipeline functions are not wrapped — they are the real functions."""
    for nome in _STEP_FUNZIONI + ["_process_rows"]:
        fn = getattr(infer, nome)
        assert not hasattr(fn, "__wrapped__"), f"{nome} risulta avvolto: il deploy pagherebbe"


# ---- the contract with the consumer ----

def test_step_order_di_plot_bench_nomina_funzioni_che_esistono_e_sono_decorate():
    """The contract that had saved @timed from removal: plot_bench.STEP_ORDER names the
    @timed functions of infer.py. If someone renames a step without touching the other file, the
    breakdown silently loses a bar: here it breaks right away."""
    src = (_PKG / "plot_bench.py").read_text()
    inizio = src.index("STEP_ORDER = [")
    # literal_eval, not eval: here we read a literal from another file, we do not run code
    step_order = ast.literal_eval(src[src.index("[", inizio):src.index("]", inizio) + 1])
    assert step_order[-1] == "total", "l'aggregato deve chiudere l'ordine"
    assert step_order[:-1] == _STEP_FUNZIONI
    sorgente_infer = (_PKG / "infer.py").read_text()
    for nome in step_order[:-1]:
        assert callable(getattr(infer, nome, None)), f"plot_bench nomina uno step inesistente: {nome}"
        assert f"@timed\ndef {nome}(" in sorgente_infer, f"{nome} e' in STEP_ORDER ma non e' decorato"
    assert "@timed_total\ndef _process_rows(" in sorgente_infer, "manca la sorgente dello step 'total'"


def test_bench_payload_ha_la_forma_che_plot_bench_legge(monkeypatch):
    """plot_bench.py:105 reads latency_us[step]['samples_us'] (a LIST: it draws a boxplot, not a
    bar). A scalar would pass json.dumps and break only when drawing."""
    monkeypatch.setitem(infer._TIMINGS, "csv_to_features", [1.0, 2.0, 3.0])
    monkeypatch.setitem(infer._TIMINGS, "total", [4.0, 5.0])
    monkeypatch.setitem(infer._BENCH_NET, "bytes", 1_000_000_000)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")     # recorded in blas_threads (single process)
    w = {"_mode": "A", "_dataset": "cse"}
    d = infer.bench_payload(w, n_flows=1000, wall=2.0, arch="X", dataset="D")
    assert d["latency_us"]["csv_to_features"]["samples_us"] == [1.0, 2.0, 3.0]
    assert d["latency_us"]["total"]["samples_us"] == [4.0, 5.0]
    assert d["throughput_flows_per_sec"] == 500          # 1000 flows / 2 s
    assert d["throughput_gbps"] == pytest.approx(4.0)    # 1e9 B * 8 / 1e9 / 2 s
    assert d["instrumented"] is True, "il JSON deve dichiararsi strumentato: non e' il deploy"
    assert d["mode"] == "A" and d["blas_threads"] == 4 and d["arch"] == "X"
    assert d["peak_rss_mb"] > 0, "il JSON deve includere il picco RSS del processo"


# ---- CLI ----

@pytest.mark.parametrize("argv,atteso", [
    (["--bench", "--bench-arch", "X"], "bench-out"),                       # output missing
    (["--bench", "--bench-out", "/tmp/x.json"], "bench-arch"),             # architecture missing
])
def test_bench_esige_out_e_arch(argv, atteso, capsys):
    with pytest.raises(SystemExit):
        infer.parse_args(["--batch", str(_SAMPLE)] + argv)
    assert atteso in capsys.readouterr().err


def test_bench_rifiuta_live_anche_quando_e_implicito(capsys):
    """--live is the implicit default: without an explicit mode args.live becomes True later,
    so the check must be done AFTER the resolution (a slip here would send --bench into an endless
    capture, where there is no wall time to derive the throughput from)."""
    with pytest.raises(SystemExit):
        infer.parse_args(["--bench", "--bench-out", "/tmp/x.json", "--bench-arch", "X"])
    assert "--bench richiede --batch o --test" in capsys.readouterr().err


def test_senza_bench_gli_attributi_restano_spenti():
    a = infer.parse_args(["--batch", str(_SAMPLE)])
    assert a.bench is False and a.bench_out is None


# ---- end-to-end: the JSON produced is readable by the consumer ----

@pytest.mark.skipif(not (_SAMPLE.exists() and _HAS_W), reason="campione o pesi reali non presenti")
def test_bench_end_to_end_somma_step_uguale_al_totale(tmp_path):
    """The measurement gate: the steps are disjoint and cover the pipeline, so their sum
    must rebuild the independently measured 'total'. If they diverge, the breakdown assigns
    the time to the wrong boxes and the bottleneck % is false.

    Subprocess (not import): the decorators are resolved at import time by reading argv, so
    the only way to really exercise the instrumented branch is a process with --bench.
    """
    out = tmp_path / "bench.json"
    r = subprocess.run([sys.executable, str(_PKG / "infer.py"), "--batch", str(_SAMPLE),
                        "--model", _MODEL, "--mode", "A", "--bench", "--bench-out", str(out),
                        "--bench-arch", "test-arch", "--bench-dataset", "campione",
                        "--alert-log", str(tmp_path / "alert.log")],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads(out.read_text())

    assert d["arch"] == "test-arch" and d["dataset"] == "campione"
    lat = d["latency_us"]
    assert "total" in lat, "manca l'aggregato"
    for s in ("csv_to_features", "forward_dae", "compute_scores_fused", "apply_fusion"):
        assert lat[s]["samples_us"], f"nessun campione per {s}"

    n_chunk = len(lat["total"]["samples_us"])
    for s, v in lat.items():
        if s != "emit_alerts":            # emit_alerts fires only on chunks WITH alerts
            assert len(v["samples_us"]) == n_chunk, f"{s}: un campione per chunk, non {len(v['samples_us'])}"

    somma = sum(sum(v["samples_us"]) for s, v in lat.items() if s != "total")
    totale = sum(lat["total"]["samples_us"])
    assert somma == pytest.approx(totale, rel=0.05), (
        f"somma degli step {somma:.1f} vs total {totale:.1f} us: gli step non coprono la pipeline")
    assert d["total_net_bytes"] > 0 and d["n_flows"] == 690


@pytest.mark.skipif(not (_SAMPLE.exists() and _HAS_W), reason="campione o pesi reali non presenti")
def test_plot_bench_consuma_il_json_e_disegna(tmp_path):
    """Closing the loop: the JSON written by infer.py --bench is exactly what plot_bench.py
    can read, and it produces the TWO figures (throughput + latency boxplot)."""
    pytest.importorskip("matplotlib")
    pytest.importorskip("seaborn")
    bench_dir, plots = tmp_path / "b", tmp_path / "p"
    bench_dir.mkdir()
    r = subprocess.run([sys.executable, str(_PKG / "infer.py"), "--batch", str(_SAMPLE),
                        "--model", _MODEL, "--bench", "--bench-out", str(bench_dir / "run.json"),
                        "--bench-arch", "test-arch", "--alert-log", str(tmp_path / "a.log")],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    r2 = subprocess.run([sys.executable, str(_PKG / "plot_bench.py"), "--bench-dir", str(bench_dir),
                         "--output", str(plots)], capture_output=True, text=True, timeout=600)
    assert r2.returncode == 0, r2.stderr[-2000:]
    prodotte = {p.name for p in plots.glob("*.png")}
    assert any("latency" in n for n in prodotte), f"boxplot latenze non generato: {prodotte}"
    assert any("throughput" in n for n in prodotte), f"figura throughput non generata: {prodotte}"
