"""N9 — dimensionamento automatico del retrain multi-seme (mandato memoria 2026-07-16, Parte 4).

Il numero di semi si calcola a runtime: N = clamp(floor((A - 1 GiB) / F), 1, T), con T = thread LOGICI
(dal 2026-07-20 il tetto e' salito dai core fisici ai thread logici, per riempire la RAM; oltre i core
reali ogni processo va a 1 thread + BLAS=1), A = MemAvailable, F = footprint per seme dal modello
dell'audit. La riserva e' un margine FISSO (RAM_RESERVE_GB), non un fattore proporzionale:
v. test_riserva_e_fissa_non_proporzionale.
Qui si prova la rilevazione della topologia su un sysfs finto (l'idioma dei test del pacchetto: file
veri in tmp_path, nessun mock di I/O), la formula, i clamp e il pinning.
"""
import json
from collections import Counter
from pathlib import Path

import pytest

import main as menu
import train


def _sysfs_finto(root, n_core=8, n_thread_per_core=2, n_pkg=1):
    """Scrive una topologia come quella esposta dal kernel: cpuN/topology/{core_id,
    physical_package_id}. Con 8 core x 2 thread i logici sono 16, i FISICI restano 8."""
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


# ---- P: core fisici, mai i thread ----

def test_physical_cores_conta_i_core_non_i_thread(tmp_path):
    _sysfs_finto(tmp_path, n_core=8, n_thread_per_core=2)
    assert menu.physical_cores(str(tmp_path)) == 8          # 16 logici -> 8 fisici


def test_physical_cores_senza_iperthreading(tmp_path):
    _sysfs_finto(tmp_path, n_core=4, n_thread_per_core=1)
    assert menu.physical_cores(str(tmp_path)) == 4


def test_physical_cores_due_socket(tmp_path):
    _sysfs_finto(tmp_path, n_core=4, n_thread_per_core=2, n_pkg=2)
    assert menu.physical_cores(str(tmp_path)) == 8          # (pkg, core) distinti, non solo core_id


def test_physical_cores_ripiega_su_lscpu_se_sysfs_assente(tmp_path, monkeypatch):
    monkeypatch.setattr(menu, "_physical_cores_lscpu", lambda: 12)
    assert menu.physical_cores(str(tmp_path / "inesistente")) == 12


def test_sibling_sets_raggruppa_i_thread_dello_stesso_core(tmp_path):
    _sysfs_finto(tmp_path, n_core=8, n_thread_per_core=2)
    sib = menu._sibling_sets(str(tmp_path))
    assert len(sib) == 8
    assert sib[0] == [0, 1] and sib[7] == [14, 15]          # numerazione del sysfs finto


# ---- T: thread logici, il tetto ai semi (dal 2026-07-20) ----

def test_logical_cores_conta_i_thread(tmp_path):
    _sysfs_finto(tmp_path, n_core=8, n_thread_per_core=2)
    assert menu.logical_cores(str(tmp_path)) == 16          # 8 core x 2 thread = 16 logici


def test_logical_cores_senza_iperthreading_uguale_ai_core(tmp_path):
    _sysfs_finto(tmp_path, n_core=6, n_thread_per_core=1)
    assert menu.logical_cores(str(tmp_path)) == 6           # niente HT: logici == fisici


def test_logical_cores_ripiega_su_os_cpu_count(tmp_path, monkeypatch):
    monkeypatch.setattr(menu.os, "cpu_count", lambda: 24)   # sysfs assente -> ripiego
    assert menu.logical_cores(str(tmp_path / "inesistente")) == 24


# ---- requisito di macchina per il retrain (>= 16 GB) ----

def test_retrain_bloccato_sotto_i_16gb():
    """Una macchina 'da 8 GB' dichiara ~7,4 GiB: deve essere fermata PRIMA di tentare il retrain
    (incidente 2026-07-20: OOM del cgroup dopo 80 minuti di paginazione)."""
    ok, tot = menu.ram_sufficiente_per_retrain(totale_gb=7.44)
    assert ok is False and tot == 7.44


def test_retrain_ammesso_su_16gb_nominali():
    """MemTotal e' SEMPRE sotto la taglia nominale: una macchina da 16 GB ne dichiara ~15. La soglia
    deve lasciarla passare, altrimenti si rifiutano macchine legittime."""
    for tot in (14.6, 15.0, 15.5):
        ok, _ = menu.ram_sufficiente_per_retrain(totale_gb=tot)
        assert ok is True, f"{tot} GiB (macchina da 16 GB) rifiutata a torto"


def test_retrain_ammesso_su_macchine_grandi():
    ok, _ = menu.ram_sufficiente_per_retrain(totale_gb=62.72)      # workstation, 64 GB nominali
    assert ok is True


def test_soglia_ram_sta_sotto_i_16_nominali():
    """La soglia non puo' essere 16.0: nessuna macchina da 16 GB dichiara 16 GiB di MemTotal."""
    assert 14.0 <= menu.RAM_MIN_TOTAL_GB < 16.0


def test_ram_non_rilevabile_non_blocca(monkeypatch):
    """Se /proc/meminfo non e' leggibile si lascia passare: meglio un tentativo che un blocco cieco
    su una macchina che il pacchetto non sa misurare."""
    monkeypatch.setattr(menu, "ram_totale_gb", lambda: None)
    ok, tot = menu.ram_sufficiente_per_retrain()
    assert ok is True and tot is None


def test_meminfo_legge_i_due_campi_distinti(monkeypatch, tmp_path):
    """MemTotal (macchina) e MemAvailable (adesso) sono campi diversi: un solo parse, due letture."""
    finto = tmp_path / "meminfo"
    finto.write_text("MemTotal:       16305432 kB\nMemAvailable:    1553276 kB\n")
    import builtins
    apri = builtins.open
    monkeypatch.setattr(builtins, "open",
                        lambda p, *a, **k: apri(finto, *a, **k) if p == "/proc/meminfo" else apri(p, *a, **k))
    assert menu._meminfo_gb("MemTotal") == pytest.approx(15.55, abs=0.01)
    assert menu._meminfo_gb("MemAvailable") == pytest.approx(1.48, abs=0.01)


# ---- F: footprint dal modello dell'audit ----

def test_footprint_lineare_nelle_righe_piu_overhead():
    assert menu.footprint_gb(0) == pytest.approx(menu.TF_OVERHEAD_GB)
    f1, f2 = menu.footprint_gb(500_000), menu.footprint_gb(1_000_000)
    assert (f2 - menu.TF_OVERHEAD_GB) == pytest.approx(2 * (f1 - menu.TF_OVERHEAD_GB))


def test_blas_infer_allineato_con_infer():
    """Il numero di thread BLAS ha UNA sola sorgente di verita': infer.BLAS_DEFAULT, dove sta anche la
    misura che lo giustifica (sweep 1-12 thread, 2026-07-20). main.py lo ripete per poter STAMPARE il
    comando in forma riproducibile, e bench_run.sh non lo ridichiara affatto (eredita da infer.py):
    cosi' il benchmark misura per costruzione la configurazione del deploy. Questo test impedisce che
    la ripetizione in main.py diverga in silenzio."""
    import infer
    assert menu.BLAS_INFER == int(infer.BLAS_DEFAULT)


def test_bench_run_non_ridichiara_i_thread_blas():
    """bench_run.sh non deve fissare un proprio default: se lo facesse, il benchmark potrebbe misurare
    una configurazione diversa da quella del deploy senza che nessuno se ne accorga."""
    script = (Path(__file__).resolve().parents[1] / "dati" / "benchmark" / "bench_run.sh").read_text()
    attivi = [l for l in script.splitlines()
              if "OPENBLAS_NUM_THREADS" in l and l.strip().startswith("export")]
    assert not attivi, f"bench_run.sh ridichiara i thread BLAS invece di ereditarli: {attivi}"


def test_size_ref_costante_allineata_col_train():
    """SIZE_REF (riferimento canonico CSE, usato nei log/guardie N4 di train.py) deve restare allineato
    fra menu.py e train.py. NB: dal 2026-07-19 non e' piu' il default di --max-rows (che e' 0 = tutte)."""
    assert menu.SIZE_REF == train.SIZE_REF


def test_footprint_lineare_nelle_righe_ancora_full_chain():
    """Ancora empirica: canary full-chain (7 passi) su lan_contaminato (seed 42, 3 epoche max).
    Il BYTES_PER_ROW e' calibrato sul picco RSS misurato con /usr/bin/time -v (canary 2026-07-19
    post-fix ingest-a-chunk, catena COMPLETA: DAE+whitening+phi+PA+hardening+calibrazione).
    F deve COPRIRE il picco full-chain e restare LINEARE nelle righe."""
    f = menu.footprint_gb(menu.CANARY_FULL_CHAIN_N_ROWS)
    assert f >= menu.CANARY_FULL_CHAIN_RSS_GB, (
        f"F({menu.CANARY_FULL_CHAIN_N_ROWS:,})={f:.2f} GiB < {menu.CANARY_FULL_CHAIN_RSS_GB} GiB "
        f"(RSS misurato del canary full-chain): BYTES_PER_ROW={menu.BYTES_PER_ROW} e' sottostimato"
    )
    assert f == pytest.approx(menu.CANARY_FULL_CHAIN_RSS_GB, rel=0.15), (
        f"F si e' scollata dall'ancora empirica full-chain ({menu.CANARY_FULL_CHAIN_RSS_GB} GiB)"
    )
    # lineare nelle righe: il termine per-riga (sopra l'overhead fisso) raddoppia col doppio delle righe
    per_riga = lambda n: menu.footprint_gb(n) - menu.TF_OVERHEAD_GB
    assert per_riga(2_000_000) == pytest.approx(2 * per_riga(1_000_000))


# ---- N: clamp (margine FISSO: N = clamp(floor((A - 1 GiB) / F), 1, P)) ----

def test_n_seeds_clamp_alto_e_il_tetto_dei_thread_logici():
    # RAM abbondante: N e' cappato dal tetto di parallelismo = thread logici (16 su 8c/16t)
    assert menu.n_seeds_auto(avail_gb=1000.0, f_gb=5.0, max_par=16) == 16


def test_n_seeds_clamp_basso_e_uno():
    """RAM insufficiente per un seme intero: si prova comunque con 1 (mai 0), sotto contenimento."""
    assert menu.n_seeds_auto(avail_gb=2.0, f_gb=5.0, max_par=16) == 1


def test_n_seeds_uno_quando_la_ram_non_copre_seme_piu_riserva():
    """Caso limite A < F + riserva: (8 - 1) / 7,88 = 0,89 -> 0 -> clamp a 1."""
    assert menu.n_seeds_auto(avail_gb=8.0, f_gb=7.88, max_par=16) == 1


def test_n_seeds_limitato_dalla_ram():
    # (55 - 1) / 5 = 10,8 -> 10, sotto il tetto di 16 thread logici: comanda la RAM, non il tetto
    assert menu.n_seeds_auto(avail_gb=55.0, f_gb=5.0, max_par=16) == 10
    # (55 - 1) / 7,88 = 6,85 -> 6: RAM ancora piu' stretta
    assert menu.n_seeds_auto(avail_gb=55.0, f_gb=7.88, max_par=16) == 6


def test_riserva_e_fissa_non_proporzionale():
    """Raddoppiando A la riserva NON raddoppia: cresce solo il numerarore (A - 1)."""
    f, p = 5.0, 100
    assert menu.n_seeds_auto(21.0, f, p) == 4       # (21-1)/5 = 4
    assert menu.n_seeds_auto(41.0, f, p) == 8       # (41-1)/5 = 8  (proporzionale avrebbe dato meno)


# ---- contenimento dell'ondata ----

def test_cap_contenimento_sta_sopra_il_bersaglio_di_dimensionamento():
    """Il cap (A - 0,5) lascia 0,5 GiB di gioco sopra il bersaglio (A - 1): uno sforamento modesto
    viene contenuto, non ucciso all'istante."""
    a = 56.0
    assert menu.containment_cap_gb(a) == pytest.approx(a - menu.CONTAINMENT_MARGIN_GB)
    assert menu.containment_cap_gb(a) > a - menu.RAM_RESERVE_GB


def test_cap_contenimento_non_scende_sotto_un_gib():
    assert menu.containment_cap_gb(0.2) == 1.0


def test_cap_contenimento_assente_se_ram_non_rilevabile():
    assert menu.containment_cap_gb(None) is None


def test_ondata_gira_dentro_un_solo_cgroup_contenuto(monkeypatch):
    """Il tetto e' a livello di ONDATA (aggregato), non per-processo: un solo scope che contiene
    tutti i semi. H5: lo script bash usa wait per-PID (non wait nudo) per raccogliere i returncode."""
    visti = {}
    monkeypatch.setattr(menu.subprocess, "run", lambda cmd, **kw: visti.update(cmd=cmd))
    monkeypatch.setattr(menu.shutil, "which", lambda _: "/usr/bin/systemd-run")   # ambiente isolato
    righe = ["OMP_NUM_THREADS=2 taskset -c 0,8 py train.py --seed 42 > a.log 2>&1 &",
             "OMP_NUM_THREADS=2 taskset -c 1,9 py train.py --seed 43 > b.log 2>&1 &"]
    menu.lancia_ondata(righe, 55.7)
    cmd = visti["cmd"]
    assert cmd[:5] == ["systemd-run", "--user", "--scope", "-p", "MemoryMax=55.7G"]
    assert cmd[5] == "--" and cmd[6] == "bash" and cmd[7] == "-c"
    inner = cmd[8]
    # entrambi i semi presenti, wait per-PID (H5), PID variables $_P0/$_P1
    assert inner.count("train.py") == 2
    assert "wait $_P0" in inner and "wait $_P1" in inner   # wait per-PID, non wait nudo


def test_ondata_scrive_exitcode_per_seme(monkeypatch, tmp_path):
    """H5 — con out_dirs, lo script bash scrive .exitcode in ogni cartella del seme."""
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
    assert visti["cmd"][0] == "bash"          # nessuno scope: si lancia comunque


def test_riga_seme_compone_env_pinning_e_log(tmp_path):
    r = menu._riga_seme("/py", "/dati/b.csv", tmp_path, 42, "0,8,1,9", 2)
    assert r.startswith("OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 ")
    assert "taskset -c 0,8,1,9" in r and "--seed 42" in r
    assert "--dataset /dati/b.csv" in r          # flag rinominato (ex --benign-csv)
    assert r.endswith("train.log 2>&1 &")        # log per seme, in background dentro l'ondata
    assert "--suspect-csv" not in r              # contaminazione esterna rimossa


def test_piano_turni_una_ondata_se_entra_in_parallelo():
    """Se i semi richiesti <= parallelismo (n_auto), un solo turno."""
    assert menu.piano_turni(4, 6) == [[0, 1, 2, 3]]
    assert menu.piano_turni(6, 6) == [[0, 1, 2, 3, 4, 5]]
    assert menu.piano_turni(1, 4) == [[0]]


def test_piano_turni_spezza_in_ondate_sequenziali():
    """Semi > n_auto: piu' turni, ognuno al piu' n_auto semi; copre tutti i semi senza doppioni."""
    t = menu.piano_turni(8, 3)
    assert t == [[0, 1, 2], [3, 4, 5], [6, 7]]
    for ns, na in [(6, 4), (10, 3), (7, 2), (5, 5), (9, 4)]:
        turni = menu.piano_turni(ns, na)
        assert all(len(o) <= na for o in turni)             # nessuna ondata sfora il parallelismo
        assert [x for o in turni for x in o] == list(range(ns))   # tutti i semi, in ordine, una volta


def test_riga_seme_senza_pinning_niente_env(tmp_path):
    r = menu._riga_seme("/py", "/dati/b.csv", tmp_path, 42, None, None)
    assert not r.startswith("OMP_NUM_THREADS")   # nessun env se non si pinna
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
    assert len(tutti) == len(set(tutti)) == 16             # nessuna CPU assegnata due volte
    for f in fette:                                        # entrambi i thread di ogni core insieme
        cpus = sorted(int(c) for c in f.split(","))
        assert cpus == list(range(cpus[0], cpus[0] + 4))


def test_taskset_un_solo_processo_prende_tutto(tmp_path):
    _sysfs_finto(tmp_path, n_core=8, n_thread_per_core=2)
    fette, per = menu.taskset_sets(1, menu._sibling_sets(str(tmp_path)))
    assert per == 8 and len(fette[0].split(",")) == 16


def _core_di(cpu, sib):
    """Indice del core FISICO a cui appartiene una CPU logica, dai sibling-set."""
    for i, g in enumerate(sib):
        if cpu in g:
            return i
    raise AssertionError(f"cpu {cpu} non appartiene a nessun core")


def test_taskset_logici_un_thread_per_processo_niente_sovrapposizioni(tmp_path):
    """Oltre i core reali: ogni processo a UNA sola CPU logica, tutte distinte (11 <= 16 logici)."""
    _sysfs_finto(tmp_path, n_core=8, n_thread_per_core=2)
    sib = menu._sibling_sets(str(tmp_path))
    fette, per = menu.taskset_logici(11, sib)
    assert per == 1                                        # 1 thread BLAS/processo -> BLAS=1
    assert len(fette) == 11
    assert all("," not in f for f in fette)               # una sola CPU logica per processo
    assert len(set(fette)) == 11                          # nessun thread logico assegnato due volte


def test_taskset_logici_riempie_i_core_distinti_prima_di_raddoppiare(tmp_path):
    """REGRESSIONE (2026-07-20): l'ordine deve prendere un fratello da OGNI core prima di raddoppiare.
    Appiattendo i sibling-set per core (0,8,1,9,...) gli 11 processi cadevano su 6 core con 2 core
    FERMI, e gli appaiati misuravano 67% di occupazione contro l'85,7% del processo solo sul core."""
    _sysfs_finto(tmp_path, n_core=8, n_thread_per_core=2)
    sib = menu._sibling_sets(str(tmp_path))
    fette, _ = menu.taskset_logici(11, sib)
    carichi = Counter(_core_di(int(f), sib) for f in fette)
    assert len(carichi) == 8, f"solo {len(carichi)} core fisici impegnati su 8: {dict(carichi)}"
    # nessun core raddoppiato mentre un altro resta fermo
    assert max(carichi.values()) - min(carichi.values()) <= 1
    assert sorted(carichi.values()) == [1, 1, 1, 1, 1, 2, 2, 2]   # 8 core, 3 raddoppiati


def test_taskset_logici_fino_ai_core_fisici_nessuna_condivisione(tmp_path):
    """Fino al numero di core fisici, nessun core ospita due processi."""
    _sysfs_finto(tmp_path, n_core=8, n_thread_per_core=2)
    sib = menu._sibling_sets(str(tmp_path))
    for n_proc in (2, 5, 8):
        fette, _ = menu.taskset_logici(n_proc, sib)
        cores = [_core_di(int(f), sib) for f in fette]
        assert len(set(cores)) == n_proc, f"{n_proc} processi su {len(set(cores))} core distinti"


def test_taskset_logici_senza_iperthreading(tmp_path):
    """Macchina senza iper-threading: un solo fratello per core, si raddoppia solo a core esauriti."""
    _sysfs_finto(tmp_path, n_core=4, n_thread_per_core=1)
    sib = menu._sibling_sets(str(tmp_path))
    fette, per = menu.taskset_logici(6, sib)
    assert per == 1 and [int(f) for f in fette] == [0, 1, 2, 3, 0, 1]


def test_pinning_ondata_oltre_i_core_reali_usa_blas_uno(tmp_path):
    """> core fisici (8): si passa a taskset_logici, core_per_proc=1 (=> BLAS=1) e 1 CPU/processo."""
    _sysfs_finto(tmp_path, n_core=8, n_thread_per_core=2)
    sib = menu._sibling_sets(str(tmp_path))
    fette, per = menu.pinning_ondata(11, p_cores=8, sib_sets=sib)
    assert per == 1 and len(fette) == 11
    assert all("," not in f for f in fette) and len(set(fette)) == 11


def test_pinning_ondata_entro_i_core_reali_da_core_interi(tmp_path):
    """<= core fisici: resta taskset_sets (interi core fisici, BLAS libero = core/processo)."""
    _sysfs_finto(tmp_path, n_core=8, n_thread_per_core=2)
    sib = menu._sibling_sets(str(tmp_path))
    fette, per = menu.pinning_ondata(4, p_cores=8, sib_sets=sib)
    assert per == 2                                        # 8 core / 4 processi = 2 core interi ciascuno
    tutti = [c for f in fette for c in f.split(",")]
    assert len(tutti) == len(set(tutti)) == 16            # tutti i thread, nessuna sovrapposizione


# ---- conteggio righe e annotazione ----

def test_count_csv_rows_esclude_l_header(tmp_path):
    p = tmp_path / "b.csv"
    p.write_text("a,b,c\n1,2,3\n4,5,6\n")
    assert menu.count_csv_rows(str(p)) == 2


def test_annota_dimensionamento_non_distrugge_il_report(tmp_path):
    """Il train_report.json lo scrive train.py: l'annotazione N9 e' un merge, non una riscrittura."""
    rep = tmp_path / "train_report.json"
    originale = {"seed": 42, "dae": {"stop_epoch": 36}, "fpr_monitor": {"A": 0.0036, "B": 0.010}}
    rep.write_text(json.dumps(originale))
    menu._annota_dimensionamento(tmp_path, {"semi_paralleli": 7, "core_fisici": 8})
    dopo = json.loads(rep.read_text())
    for k, v in originale.items():
        assert dopo[k] == v                                # nulla di train.py si perde
    assert dopo["dimensionamento"]["semi_paralleli"] == 7


def test_annota_dimensionamento_ignora_i_retrain_falliti(tmp_path):
    menu._annota_dimensionamento(tmp_path, {"semi_paralleli": 1})   # nessun report: non deve alzare


# ---- composizione del comando (il pinning deve arrivare davvero al processo) ----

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
    assert visti["env"]["OMP_NUM_THREADS"] == "2"           # TF ignora questi, ma BLAS no
    assert visti["env"]["OPENBLAS_NUM_THREADS"] == "2"
    stampato = capsys.readouterr().out
    assert "OMP_NUM_THREADS=2 taskset -c 0,8,1,9" in stampato   # comando riproducibile da shell


def test_run_senza_pinning_resta_il_comando_di_prima(monkeypatch):
    visti = {}
    monkeypatch.setattr(menu.subprocess, "run", lambda cmd, **kw: visti.update(cmd=cmd, env=kw.get("env")))
    menu.run("/usr/bin/python3", "infer.py", ["--mode", "A"])
    assert visti["cmd"][0] == "/usr/bin/python3" and visti["env"] is None
