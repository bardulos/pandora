"""Gate del breakdown per-step delle latenze (WP-10, 2026-07-17).

Il pacchetto aveva la strumentazione a meta': `@timed` decorava il solo `emit_alerts`, `--bench` non
era registrato in argparse e `_TIMINGS` non veniva mai letto — mentre il consumatore (plot_bench.py)
era gia' pronto e ne dichiarava il contratto in STEP_ORDER. Qui si prova che il sistema e' completo e,
soprattutto, che **accenderlo non costa nulla a chi non lo accende**: a --bench spento il decoratore
e' l'identita' (proprieta' descritta nel report, cap4 §«Temporizzazione a costo zero»), quindi il
percorso di deploy resta quello di prima — non «quasi», proprio lo stesso oggetto funzione.
"""
import ast
import json
import subprocess
import sys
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

# I 5 step cronometrabili + l'aggregato, nell'ordine dichiarato da plot_bench.py.
_STEP_FUNZIONI = ["csv_to_features", "forward_dae", "compute_scores_fused", "apply_fusion",
                  "emit_alerts"]


# ---- costo zero a deploy: il decoratore si risolve a tempo di import ----

def test_timed_e_la_funzione_identita_senza_bench(monkeypatch):
    """Il gate del deploy: senza --bench negli argv, timed NON avvolge — restituisce lo STESSO
    oggetto. Niente wrapper, niente test booleano per chiamata, niente costo."""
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
    assert g.__name__ == "f"          # functools.wraps preservato
    assert g(21) == 42                # e non altera il risultato


def test_i_moduli_decorati_sono_intatti_sotto_pytest():
    """Contro-prova della proprieta' sopra: in questa sessione (--bench assente dagli argv) le
    funzioni della pipeline non sono avvolte — sono le funzioni vere."""
    for nome in _STEP_FUNZIONI + ["_process_rows"]:
        fn = getattr(infer, nome)
        assert not hasattr(fn, "__wrapped__"), f"{nome} risulta avvolto: il deploy pagherebbe"


# ---- il contratto col consumatore ----

def test_step_order_di_plot_bench_nomina_funzioni_che_esistono_e_sono_decorate():
    """Il contratto che aveva salvato @timed dalla rimozione: plot_bench.STEP_ORDER nomina le
    funzioni @timed di infer.py. Se qualcuno rinomina uno step senza toccare l'altro file, il
    breakdown perde silenziosamente una barra: qui si rompe subito."""
    src = (_PKG / "plot_bench.py").read_text()
    inizio = src.index("STEP_ORDER = [")
    # literal_eval, non eval: qui si legge un letterale da un altro file, non si esegue codice
    step_order = ast.literal_eval(src[src.index("[", inizio):src.index("]", inizio) + 1])
    assert step_order[-1] == "total", "l'aggregato deve chiudere l'ordine"
    assert step_order[:-1] == _STEP_FUNZIONI
    sorgente_infer = (_PKG / "infer.py").read_text()
    for nome in step_order[:-1]:
        assert callable(getattr(infer, nome, None)), f"plot_bench nomina uno step inesistente: {nome}"
        assert f"@timed\ndef {nome}(" in sorgente_infer, f"{nome} e' in STEP_ORDER ma non e' decorato"
    assert "@timed_total\ndef _process_rows(" in sorgente_infer, "manca la sorgente dello step 'total'"


def test_bench_payload_ha_la_forma_che_plot_bench_legge(monkeypatch):
    """plot_bench.py:105 legge latency_us[step]['samples_us'] (una LISTA: fa un boxplot, non una
    barra). Uno scalare passerebbe json.dumps e romperebbe solo al disegno."""
    monkeypatch.setitem(infer._TIMINGS, "csv_to_features", [1.0, 2.0, 3.0])
    monkeypatch.setitem(infer._TIMINGS, "total", [4.0, 5.0])
    monkeypatch.setitem(infer._BENCH_NET, "bytes", 1_000_000_000)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")     # registrato in blas_threads (monoprocesso)
    w = {"_mode": "A", "_dataset": "cse"}
    d = infer.bench_payload(w, n_flows=1000, wall=2.0, arch="X", dataset="D")
    assert d["latency_us"]["csv_to_features"]["samples_us"] == [1.0, 2.0, 3.0]
    assert d["latency_us"]["total"]["samples_us"] == [4.0, 5.0]
    assert d["throughput_flows_per_sec"] == 500          # 1000 flussi / 2 s
    assert d["throughput_gbps"] == pytest.approx(4.0)    # 1e9 B * 8 / 1e9 / 2 s
    assert d["instrumented"] is True, "il JSON deve dichiararsi strumentato: non e' il deploy"
    assert d["mode"] == "A" and d["blas_threads"] == 4 and d["arch"] == "X"
    assert d["peak_rss_mb"] > 0, "il JSON deve includere il picco RSS del processo"


# ---- CLI ----

@pytest.mark.parametrize("argv,atteso", [
    (["--bench", "--bench-arch", "X"], "bench-out"),                       # manca l'output
    (["--bench", "--bench-out", "/tmp/x.json"], "bench-arch"),             # manca l'architettura
])
def test_bench_esige_out_e_arch(argv, atteso, capsys):
    with pytest.raises(SystemExit):
        infer.parse_args(["--batch", str(_SAMPLE)] + argv)
    assert atteso in capsys.readouterr().err


def test_bench_rifiuta_live_anche_quando_e_implicito(capsys):
    """--live e' il default implicito: senza modalita' esplicita args.live diventa True a valle,
    quindi il controllo va fatto DOPO la risoluzione (una svista qui manderebbe --bench in cattura
    infinita, dove non esiste un wall da cui ricavare il throughput)."""
    with pytest.raises(SystemExit):
        infer.parse_args(["--bench", "--bench-out", "/tmp/x.json", "--bench-arch", "X"])
    assert "--bench richiede --batch o --test" in capsys.readouterr().err


def test_senza_bench_gli_attributi_restano_spenti():
    a = infer.parse_args(["--batch", str(_SAMPLE)])
    assert a.bench is False and a.bench_out is None


# ---- end-to-end: il JSON prodotto e' leggibile dal consumatore ----

@pytest.mark.skipif(not (_SAMPLE.exists() and _HAS_W), reason="campione o pesi reali non presenti")
def test_bench_end_to_end_somma_step_uguale_al_totale(tmp_path):
    """Il gate della misura: gli step sono disgiunti e coprono la pipeline, quindi la loro somma
    deve ricostruire il 'total' misurato indipendentemente. Se divergono, il breakdown attribuisce
    il tempo a caselle sbagliate e la % del collo di bottiglia e' falsa.

    Sottoprocesso (non import): i decoratori si risolvono a tempo di import leggendo argv, quindi
    l'unico modo di esercitare il ramo istrumentato per davvero e' un processo con --bench.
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
        if s != "emit_alerts":            # emit_alerts scatta solo sui chunk CON alert
            assert len(v["samples_us"]) == n_chunk, f"{s}: un campione per chunk, non {len(v['samples_us'])}"

    somma = sum(sum(v["samples_us"]) for s, v in lat.items() if s != "total")
    totale = sum(lat["total"]["samples_us"])
    assert somma == pytest.approx(totale, rel=0.05), (
        f"somma degli step {somma:.1f} vs total {totale:.1f} us: gli step non coprono la pipeline")
    assert d["total_net_bytes"] > 0 and d["n_flows"] == 690


@pytest.mark.skipif(not (_SAMPLE.exists() and _HAS_W), reason="campione o pesi reali non presenti")
def test_plot_bench_consuma_il_json_e_disegna(tmp_path):
    """Chiusura del giro: il JSON scritto da infer.py --bench e' esattamente cio' che plot_bench.py
    sa leggere, e produce le DUE figure (throughput + boxplot delle latenze)."""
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
