"""N9 — automatic sizing of the multi-seed retrain (memory mandate 2026-07-16, Part 4).

The number of seeds is computed at runtime: N = clamp(floor((A - 1 GiB) / F), 1, T), with T = LOGICAL threads
(since 2026-07-20 the cap has moved from the physical cores to the logical threads, to fill the RAM; beyond
the real cores every process gets 1 thread + BLAS=1), A = MemAvailable, F = footprint per seed from the
audit model. The reserve is a FIXED margin (RAM_RESERVE_GB), not a proportional factor:
see test_riserva_e_fissa_non_proporzionale.
Here we test the topology detection on a fake sysfs (the idiom of the package tests: real
files in tmp_path, no I/O mocks), the formula, the clamps and the pinning.
"""
import json
from collections import Counter
from pathlib import Path

import pytest

import main as menu
import train


def _sysfs_finto(root, n_core=8, n_thread_per_core=2, n_pkg=1):
    """Write a topology like the one exposed by the kernel: cpuN/topology/{core_id,
    physical_package_id}. With 8 cores x 2 threads there are 16 logical CPUs, the PHYSICAL ones stay 8."""
    cpu = 0
    for pkg in range(n_pkg):
        for core in range(n_core):
            for _ in range(n_thread_per_core):
                topo = root / f"cpu{cpu}" / "topology"
                topo.mkdir(parents=True)
                (topo / "core_id").write_text(f"{core}\n")
                (topo / "physical_package_id").write_text(f"{pkg}\n")
                cpu += 1
    return root


# ---- P: physical cores, never the threads ----

def test_physical_cores_conta_i_core_non_i_thread(tmp_path):
    _sysfs_finto(tmp_path, n_core=8, n_thread_per_core=2)
    assert menu.physical_cores(str(tmp_path)) == 8          # 16 logical -> 8 physical


def test_physical_cores_senza_iperthreading(tmp_path):
    _sysfs_finto(tmp_path, n_core=4, n_thread_per_core=1)
    assert menu.physical_cores(str(tmp_path)) == 4


def test_physical_cores_due_socket(tmp_path):
    _sysfs_finto(tmp_path, n_core=4, n_thread_per_core=2, n_pkg=2)
    assert menu.physical_cores(str(tmp_path)) == 8          # distinct (pkg, core), not just core_id


def test_physical_cores_ripiega_su_lscpu_se_sysfs_assente(tmp_path, monkeypatch):
    monkeypatch.setattr(menu, "_physical_cores_lscpu", lambda: 12)
    assert menu.physical_cores(str(tmp_path / "inesistente")) == 12


def test_sibling_sets_raggruppa_i_thread_dello_stesso_core(tmp_path):
    _sysfs_finto(tmp_path, n_core=8, n_thread_per_core=2)
    sib = menu._sibling_sets(str(tmp_path))
    assert len(sib) == 8
    assert sib[0] == [0, 1] and sib[7] == [14, 15]          # numbering of the fake sysfs


# ---- T: logical threads, the cap on seeds (since 2026-07-20) ----

def test_logical_cores_conta_i_thread(tmp_path):
    _sysfs_finto(tmp_path, n_core=8, n_thread_per_core=2)
    assert menu.logical_cores(str(tmp_path)) == 16          # 8 cores x 2 threads = 16 logical


def test_logical_cores_senza_iperthreading_uguale_ai_core(tmp_path):
    _sysfs_finto(tmp_path, n_core=6, n_thread_per_core=1)
    assert menu.logical_cores(str(tmp_path)) == 6           # no HT: logical == physical


def test_logical_cores_ripiega_su_os_cpu_count(tmp_path, monkeypatch):
    monkeypatch.setattr(menu.os, "cpu_count", lambda: 24)   # sysfs absent -> fallback
    assert menu.logical_cores(str(tmp_path / "inesistente")) == 24


# ---- machine requirement for the retrain (>= 16 GB) ----

def test_retrain_bloccato_sotto_i_16gb():
    """An '8 GB' machine reports ~7.4 GiB: it must be stopped BEFORE attempting the retrain
    (incident of 2026-07-20: cgroup OOM after 80 minutes of paging)."""
    ok, tot = menu.ram_sufficiente_per_retrain(totale_gb=7.44)
    assert ok is False and tot == 7.44


def test_retrain_ammesso_su_16gb_nominali():
    """MemTotal is ALWAYS below the nominal size: a 16 GB machine reports ~15. The threshold
    must let it pass, otherwise legitimate machines are refused."""
    for tot in (14.6, 15.0, 15.5):
        ok, _ = menu.ram_sufficiente_per_retrain(totale_gb=tot)
        assert ok is True, f"{tot} GiB (macchina da 16 GB) rifiutata a torto"


def test_retrain_ammesso_su_macchine_grandi():
    ok, _ = menu.ram_sufficiente_per_retrain(totale_gb=62.72)      # workstation, 64 GB nominal
    assert ok is True


def test_soglia_ram_sta_sotto_i_16_nominali():
    """The threshold cannot be 16.0: no 16 GB machine reports 16 GiB of MemTotal."""
    assert 14.0 <= menu.RAM_MIN_TOTAL_GB < 16.0


def test_ram_non_rilevabile_non_blocca(monkeypatch):
    """If /proc/meminfo is not readable we let it pass: better an attempt than a blind block
    on a machine the package cannot measure."""
    monkeypatch.setattr(menu, "ram_totale_gb", lambda: None)
    ok, tot = menu.ram_sufficiente_per_retrain()
    assert ok is True and tot is None


def test_meminfo_legge_i_due_campi_distinti(monkeypatch, tmp_path):
    """MemTotal (machine) and MemAvailable (now) are different fields: one parser, two reads."""
    finto = tmp_path / "meminfo"
    finto.write_text("MemTotal:       16305432 kB\nMemAvailable:    1553276 kB\n")
    import builtins
    apri = builtins.open
    monkeypatch.setattr(builtins, "open",
                        lambda p, *a, **k: apri(finto, *a, **k) if p == "/proc/meminfo" else apri(p, *a, **k))
    assert menu._meminfo_gb("MemTotal") == pytest.approx(15.55, abs=0.01)
    assert menu._meminfo_gb("MemAvailable") == pytest.approx(1.48, abs=0.01)


# ---- F: footprint from the audit model ----

def test_footprint_lineare_nelle_righe_piu_overhead():
    assert menu.footprint_gb(0) == pytest.approx(menu.TF_OVERHEAD_GB)
    f1, f2 = menu.footprint_gb(500_000), menu.footprint_gb(1_000_000)
    assert (f2 - menu.TF_OVERHEAD_GB) == pytest.approx(2 * (f1 - menu.TF_OVERHEAD_GB))


def test_blas_infer_allineato_con_infer():
    """The number of BLAS threads has ONE source of truth: infer.BLAS_DEFAULT, where the measurement
    that justifies it also lives (1-12 thread sweep, 2026-07-20). main.py repeats it to be able to PRINT the
    command in reproducible form, and bench_run.sh does not redeclare it at all (it inherits from infer.py):
    so the benchmark measures the deploy configuration by construction. This test prevents
    the repetition in main.py from silently diverging."""
    import infer
    assert menu.BLAS_INFER == int(infer.BLAS_DEFAULT)


def test_bench_run_non_ridichiara_i_thread_blas():
    """bench_run.sh must not set its own default: if it did, the benchmark could measure
    a configuration different from the deploy one without anyone noticing."""
    script = (Path(__file__).resolve().parents[1] / "data" / "benchmark" / "bench_run.sh").read_text()
    attivi = [l for l in script.splitlines()
              if "OPENBLAS_NUM_THREADS" in l and l.strip().startswith("export")]
    assert not attivi, f"bench_run.sh ridichiara i thread BLAS invece di ereditarli: {attivi}"


def test_size_ref_costante_allineata_col_train():
    """SIZE_REF (canonical CSE reference, used in the N4 logs/guards of train.py) must stay aligned
    between menu.py and train.py. NB: since 2026-07-19 it is no longer the default of --max-rows (which is 0 = all)."""
    assert menu.SIZE_REF == train.SIZE_REF


def test_footprint_lineare_nelle_righe_ancora_full_chain():
    """Empirical anchor: full-chain canary (7 steps) on lan_contaminated (seed 42, 3 epochs max).
    BYTES_PER_ROW is calibrated on the peak RSS measured with /usr/bin/time -v (canary 2026-07-19
    after the chunked-ingest fix, FULL chain: DAE+whitening+phi+PA+hardening+calibration).
    F must COVER the full-chain peak and stay LINEAR in the rows."""
    f = menu.footprint_gb(menu.CANARY_FULL_CHAIN_N_ROWS)
    assert f >= menu.CANARY_FULL_CHAIN_RSS_GB, (
        f"F({menu.CANARY_FULL_CHAIN_N_ROWS:,})={f:.2f} GiB < {menu.CANARY_FULL_CHAIN_RSS_GB} GiB "
        f"(RSS misurato del canary full-chain): BYTES_PER_ROW={menu.BYTES_PER_ROW} e' sottostimato"
    )
    assert f == pytest.approx(menu.CANARY_FULL_CHAIN_RSS_GB, rel=0.15), (
        f"F si e' scollata dall'ancora empirica full-chain ({menu.CANARY_FULL_CHAIN_RSS_GB} GiB)"
    )
    # linear in the rows: the per-row term (above the fixed overhead) doubles with twice the rows
    per_riga = lambda n: menu.footprint_gb(n) - menu.TF_OVERHEAD_GB
    assert per_riga(2_000_000) == pytest.approx(2 * per_riga(1_000_000))


# ---- N: clamp (FIXED margin: N = clamp(floor((A - 1 GiB) / F), 1, P)) ----

def test_n_seeds_clamp_alto_e_il_tetto_dei_thread_logici():
    # plenty of RAM: N is capped by the parallelism ceiling = logical threads (16 on 8c/16t)
    assert menu.n_seeds_auto(avail_gb=1000.0, f_gb=5.0, max_par=16) == 16


def test_n_seeds_clamp_basso_e_uno():
    """RAM insufficient for a whole seed: we still try with 1 (never 0), under containment."""
    assert menu.n_seeds_auto(avail_gb=2.0, f_gb=5.0, max_par=16) == 1


def test_n_seeds_uno_quando_la_ram_non_copre_seme_piu_riserva():
    """Edge case A < F + reserve: (8 - 1) / 7.88 = 0.89 -> 0 -> clamp to 1."""
    assert menu.n_seeds_auto(avail_gb=8.0, f_gb=7.88, max_par=16) == 1


def test_n_seeds_limitato_dalla_ram():
    # (55 - 1) / 5 = 10.8 -> 10, below the cap of 16 logical threads: RAM rules, not the cap
    assert menu.n_seeds_auto(avail_gb=55.0, f_gb=5.0, max_par=16) == 10
    # (55 - 1) / 7.88 = 6.85 -> 6: RAM even tighter
    assert menu.n_seeds_auto(avail_gb=55.0, f_gb=7.88, max_par=16) == 6


def test_riserva_e_fissa_non_proporzionale():
    """Doubling A does NOT double the reserve: only the numerator (A - 1) grows."""
    f, p = 5.0, 100
    assert menu.n_seeds_auto(21.0, f, p) == 4       # (21-1)/5 = 4
    assert menu.n_seeds_auto(41.0, f, p) == 8       # (41-1)/5 = 8  (proportional would have given less)


# ---- containment of the wave ----

def test_cap_contenimento_sta_sopra_il_bersaglio_di_dimensionamento():
    """The cap (A - 0.5) leaves 0.5 GiB of slack above the target (A - 1): a modest overshoot
    is contained, not killed instantly."""
    a = 56.0
    assert menu.containment_cap_gb(a) == pytest.approx(a - menu.CONTAINMENT_MARGIN_GB)
    assert menu.containment_cap_gb(a) > a - menu.RAM_RESERVE_GB


def test_cap_contenimento_non_scende_sotto_un_gib():
    assert menu.containment_cap_gb(0.2) == 1.0


def test_cap_contenimento_assente_se_ram_non_rilevabile():
    assert menu.containment_cap_gb(None) is None


def test_ondata_gira_dentro_un_solo_cgroup_contenuto(monkeypatch):
    """The cap is at WAVE level (aggregate), not per process: a single scope containing
    all the seeds. H5: the bash script uses per-PID wait (not bare wait) to collect the return codes."""
    visti = {}
    monkeypatch.setattr(menu.subprocess, "run", lambda cmd, **kw: visti.update(cmd=cmd))
    monkeypatch.setattr(menu.shutil, "which", lambda _: "/usr/bin/systemd-run")   # isolated environment
    righe = ["OMP_NUM_THREADS=2 taskset -c 0,8 py train.py --seed 42 > a.log 2>&1 &",
             "OMP_NUM_THREADS=2 taskset -c 1,9 py train.py --seed 43 > b.log 2>&1 &"]
    menu.lancia_ondata(righe, 55.7)
    cmd = visti["cmd"]
    assert cmd[:5] == ["systemd-run", "--user", "--scope", "-p", "MemoryMax=55.7G"]
    assert cmd[5] == "--" and cmd[6] == "bash" and cmd[7] == "-c"
    inner = cmd[8]
    # both seeds present, per-PID wait (H5), PID variables $_P0/$_P1
    assert inner.count("train.py") == 2
    assert "wait $_P0" in inner and "wait $_P1" in inner   # per-PID wait, not bare wait


def test_ondata_scrive_exitcode_per_seme(monkeypatch, tmp_path):
    """H5 — with out_dirs, the bash script writes .exitcode in every seed folder."""
    visti = {}
    monkeypatch.setattr(menu.subprocess, "run", lambda cmd, **kw: visti.update(cmd=cmd))
    out1, out2 = tmp_path / "s42", tmp_path / "s43"
    out1.mkdir(); out2.mkdir()
    righe = ["py train.py --seed 42 > a.log 2>&1 &", "py train.py --seed 43 > b.log 2>&1 &"]
    menu.lancia_ondata(righe, None, out_dirs=[out1, out2])
    inner = visti["cmd"][2]   # bash -c <inner>
    assert str(out1 / ".exitcode") in inner and str(out2 / ".exitcode") in inner


def test_ondata_senza_cap_se_ram_non_rilevabile(monkeypatch):
    visti = {}
    monkeypatch.setattr(menu.subprocess, "run", lambda cmd, **kw: visti.update(cmd=cmd))
    menu.lancia_ondata(["py train.py --seed 42 &"], None)
    assert visti["cmd"][0] == "bash"          # no scope: it launches anyway


def test_riga_seme_compone_env_pinning_e_log(tmp_path):
    r = menu._riga_seme("/py", "/data/b.csv", tmp_path, 42, "0,8,1,9", 2)
    assert r.startswith("OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 ")
    assert "taskset -c 0,8,1,9" in r and "--seed 42" in r
    assert "--dataset /data/b.csv" in r          # renamed flag (formerly --benign-csv)
    assert r.endswith("train.log 2>&1 &")        # per-seed log, in the background inside the wave
    assert "--suspect-csv" not in r              # external contamination removed


def test_piano_turni_una_ondata_se_entra_in_parallelo():
    """If the requested seeds <= parallelism (n_auto), a single wave."""
    assert menu.piano_turni(4, 6) == [[0, 1, 2, 3]]
    assert menu.piano_turni(6, 6) == [[0, 1, 2, 3, 4, 5]]
    assert menu.piano_turni(1, 4) == [[0]]


def test_piano_turni_spezza_in_ondate_sequenziali():
    """Seeds > n_auto: several waves, each of at most n_auto seeds; covers all seeds without duplicates."""
    t = menu.piano_turni(8, 3)
    assert t == [[0, 1, 2], [3, 4, 5], [6, 7]]
    for ns, na in [(6, 4), (10, 3), (7, 2), (5, 5), (9, 4)]:
        turni = menu.piano_turni(ns, na)
        assert all(len(o) <= na for o in turni)             # no wave exceeds the parallelism
        assert [x for o in turni for x in o] == list(range(ns))   # all seeds, in order, once


def test_riga_seme_senza_pinning_niente_env(tmp_path):
    r = menu._riga_seme("/py", "/data/b.csv", tmp_path, 42, None, None)
    assert not r.startswith("OMP_NUM_THREADS")   # no env if there is no pinning
    assert "taskset" not in r


@pytest.mark.parametrize("avail,f,p", [(None, 5.0, 8), (55.0, None, 8), (55.0, 5.0, None)])
def test_n_seeds_prudente_se_qualcosa_non_e_rilevabile(avail, f, p):
    assert menu.n_seeds_auto(avail, f, p) == 1


# ---- pinning ----

def test_taskset_assegna_core_fisici_interi_senza_sovrapposizioni(tmp_path):
    _sysfs_finto(tmp_path, n_core=8, n_thread_per_core=2)
    sib = menu._sibling_sets(str(tmp_path))
    fette, per = menu.taskset_sets(4, sib)
    assert len(fette) == 4 and per == 2
    tutti = [c for f in fette for c in f.split(",")]
    assert len(tutti) == len(set(tutti)) == 16             # no CPU assigned twice
    for f in fette:                                        # both threads of every core together
        cpus = sorted(int(c) for c in f.split(","))
        assert cpus == list(range(cpus[0], cpus[0] + 4))


def test_taskset_un_solo_processo_prende_tutto(tmp_path):
    _sysfs_finto(tmp_path, n_core=8, n_thread_per_core=2)
    fette, per = menu.taskset_sets(1, menu._sibling_sets(str(tmp_path)))
    assert per == 8 and len(fette[0].split(",")) == 16


def _core_di(cpu, sib):
    """Index of the PHYSICAL core a logical CPU belongs to, from the sibling sets."""
    for i, g in enumerate(sib):
        if cpu in g:
            return i
    raise AssertionError(f"cpu {cpu} non appartiene a nessun core")


def test_taskset_logici_un_thread_per_processo_niente_sovrapposizioni(tmp_path):
    """Beyond the real cores: every process on ONE logical CPU, all distinct (11 <= 16 logical)."""
    _sysfs_finto(tmp_path, n_core=8, n_thread_per_core=2)
    sib = menu._sibling_sets(str(tmp_path))
    fette, per = menu.taskset_logici(11, sib)
    assert per == 1                                        # 1 BLAS thread/process -> BLAS=1
    assert len(fette) == 11
    assert all("," not in f for f in fette)               # a single logical CPU per process
    assert len(set(fette)) == 11                          # no logical thread assigned twice


def test_taskset_logici_riempie_i_core_distinti_prima_di_raddoppiare(tmp_path):
    """REGRESSION (2026-07-20): the order must take one sibling from EVERY core before doubling up.
    Flattening the sibling sets per core (0,8,1,9,...) put the 11 processes on 6 cores with 2 cores
    IDLE, and the paired ones measured 67% utilisation against 85.7% for a process alone on its core."""
    _sysfs_finto(tmp_path, n_core=8, n_thread_per_core=2)
    sib = menu._sibling_sets(str(tmp_path))
    fette, _ = menu.taskset_logici(11, sib)
    carichi = Counter(_core_di(int(f), sib) for f in fette)
    assert len(carichi) == 8, f"solo {len(carichi)} core fisici impegnati su 8: {dict(carichi)}"
    # no core doubled while another one stays idle
    assert max(carichi.values()) - min(carichi.values()) <= 1
    assert sorted(carichi.values()) == [1, 1, 1, 1, 1, 2, 2, 2]   # 8 cores, 3 doubled


def test_taskset_logici_fino_ai_core_fisici_nessuna_condivisione(tmp_path):
    """Up to the number of physical cores, no core hosts two processes."""
    _sysfs_finto(tmp_path, n_core=8, n_thread_per_core=2)
    sib = menu._sibling_sets(str(tmp_path))
    for n_proc in (2, 5, 8):
        fette, _ = menu.taskset_logici(n_proc, sib)
        cores = [_core_di(int(f), sib) for f in fette]
        assert len(set(cores)) == n_proc, f"{n_proc} processi su {len(set(cores))} core distinti"


def test_taskset_logici_senza_iperthreading(tmp_path):
    """Machine without hyper-threading: one sibling per core, doubling only once the cores run out."""
    _sysfs_finto(tmp_path, n_core=4, n_thread_per_core=1)
    sib = menu._sibling_sets(str(tmp_path))
    fette, per = menu.taskset_logici(6, sib)
    assert per == 1 and [int(f) for f in fette] == [0, 1, 2, 3, 0, 1]


def test_pinning_ondata_oltre_i_core_reali_usa_blas_uno(tmp_path):
    """> physical cores (8): switch to taskset_logici, core_per_proc=1 (=> BLAS=1) and 1 CPU/process."""
    _sysfs_finto(tmp_path, n_core=8, n_thread_per_core=2)
    sib = menu._sibling_sets(str(tmp_path))
    fette, per = menu.pinning_ondata(11, p_cores=8, sib_sets=sib)
    assert per == 1 and len(fette) == 11
    assert all("," not in f for f in fette) and len(set(fette)) == 11


def test_pinning_ondata_entro_i_core_reali_da_core_interi(tmp_path):
    """<= physical cores: keep taskset_sets (whole physical cores, free BLAS = cores/process)."""
    _sysfs_finto(tmp_path, n_core=8, n_thread_per_core=2)
    sib = menu._sibling_sets(str(tmp_path))
    fette, per = menu.pinning_ondata(4, p_cores=8, sib_sets=sib)
    assert per == 2                                        # 8 cores / 4 processes = 2 whole cores each
    tutti = [c for f in fette for c in f.split(",")]
    assert len(tutti) == len(set(tutti)) == 16            # all threads, no overlap


# ---- row count and annotation ----

def test_count_csv_rows_esclude_l_header(tmp_path):
    p = tmp_path / "b.csv"
    p.write_text("a,b,c\n1,2,3\n4,5,6\n")
    assert menu.count_csv_rows(str(p)) == 2


def test_annota_dimensionamento_non_distrugge_il_report(tmp_path):
    """train_report.json is written by train.py: the N9 annotation is a merge, not a rewrite."""
    rep = tmp_path / "train_report.json"
    originale = {"seed": 42, "dae": {"stop_epoch": 36}, "fpr_monitor": {"A": 0.0036, "B": 0.010}}
    rep.write_text(json.dumps(originale))
    menu._annota_dimensionamento(tmp_path, {"semi_paralleli": 7, "core_fisici": 8})
    dopo = json.loads(rep.read_text())
    for k, v in originale.items():
        assert dopo[k] == v                                # nothing from train.py is lost
    assert dopo["dimensionamento"]["semi_paralleli"] == 7


def test_annota_dimensionamento_ignora_i_retrain_falliti(tmp_path):
    menu._annota_dimensionamento(tmp_path, {"semi_paralleli": 1})   # no report: must not raise


# ---- command composition (the pinning must really reach the process) ----

def test_run_compone_taskset_ed_env_e_resta_ripetibile_a_mano(monkeypatch, capsys):
    visti = {}

    class FakePopen:
        def __init__(self, cmd, **kw):
            visti["cmd"], visti["env"] = cmd, kw.get("env")

    monkeypatch.setattr(menu.subprocess, "Popen", FakePopen)
    menu.run("/usr/bin/python3", "train.py", ["--seed", "42"], background=True,
             cpus="0,8,1,9", threads=2)
    assert visti["cmd"][0] == "setsid"
    assert visti["cmd"][1:4] == ["taskset", "-c", "0,8,1,9"]
    assert visti["env"]["OMP_NUM_THREADS"] == "2"           # TF ignores these, but BLAS does not
    assert visti["env"]["OPENBLAS_NUM_THREADS"] == "2"
    stampato = capsys.readouterr().out
    assert "OMP_NUM_THREADS=2 taskset -c 0,8,1,9" in stampato   # command reproducible from a shell


def test_run_senza_pinning_resta_il_comando_di_prima(monkeypatch):
    visti = {}
    monkeypatch.setattr(menu.subprocess, "run", lambda cmd, **kw: visti.update(cmd=cmd, env=kw.get("env")))
    menu.run("/usr/bin/python3", "infer.py", ["--mode", "A"])
    assert visti["cmd"][0] == "/usr/bin/python3" and visti["env"] is None
