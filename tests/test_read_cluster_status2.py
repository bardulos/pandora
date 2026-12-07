"""Test WP-3a bis — funzioni pure di tools/read_cluster_status2.py (nessuna rete/I-O).

Pattern repo: sys.path.insert(tools) + import delle sole funzioni pure."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
_TOOL = Path(__file__).resolve().parent.parent / "tools" / "read_cluster_status2.py"
if not _TOOL.exists():
    pytest.skip(f"fuori dal perimetro pubblicato: {_TOOL.name}", allow_module_level=True)

from read_cluster_status2 import (  # noqa: E402
    build_remote_cmd,
    classify_job,
    filter_real_errors,
    historical_sec_total,
    is_benign_line,
    parse_collect_output,
    parse_proc_args,
    parse_start_ts,
    project_eta,
)


# ---- parse_start_ts ----

def test_parse_start_ts_trova_il_primo_timestamp():
    text = "riga inutile\nI0000 00:00:1783591410.910099    3442 port.cc:153] messaggio\naltro"
    assert parse_start_ts(text) == 1783591410.910099


def test_parse_start_ts_nessun_pattern_ritorna_none():
    assert parse_start_ts("nessun timestamp qui") is None


def test_parse_start_ts_stringa_vuota_ritorna_none():
    assert parse_start_ts("") is None


def test_parse_start_ts_prende_solo_il_primo_se_multipli():
    text = "I0000 00:00:100.0 a\nI0000 00:00:200.0 b"
    assert parse_start_ts(text) == 100.0


# ---- is_benign_line / filter_real_errors ----

def test_is_benign_line_onednn_round_off():
    line = "...floating-point round-off errors from different computation orders..."
    assert is_benign_line(line) is True


def test_is_benign_line_cuinit():
    line = "E0000 ... failed call to cuInit: INTERNAL: CUDA error: Failed call to cuInit: UNKNOWN ERROR (303)"
    assert is_benign_line(line) is True


def test_is_benign_line_riga_pulita_non_benigna():
    assert is_benign_line("EPOCH 3/100 best_ap=0.5 @ep2 H_L=7.1") is False


def test_filter_real_errors_scarta_onednn_e_cuinit():
    lines = [
        "I0000 ... oneDNN custom operations are on. ... round-off errors from different ...",
        "E0000 ... failed call to cuInit: INTERNAL: CUDA error: Failed call to cuInit: UNKNOWN ERROR (303)",
    ]
    assert filter_real_errors(lines) == []


def test_filter_real_errors_tiene_traceback_vero():
    lines = [
        "oneDNN custom operations are on. floating-point round-off errors",
        "Traceback (most recent call last):",
        "MemoryError: OOM killed",
    ]
    out = filter_real_errors(lines)
    assert "Traceback (most recent call last):" in out
    assert "MemoryError: OOM killed" in out
    assert len(out) == 2


def test_filter_real_errors_lista_vuota():
    assert filter_real_errors([]) == []


# ---- parse_proc_args ----

def test_parse_proc_args_estrae_rate_lr_seed():
    cmdline = ("12345 nice -n 19 ionice -c 3 <HOME>/venv/bin/python "
               "tools/dae_entropy_contam.py train --seed 42 --rate 0.005 --lr 1e-3 "
               "--data-dir <HOME>/dae_data_91 --out out.json --max-epochs 100 "
               "--threads 1 --weights-dir wdir")
    assert parse_proc_args(cmdline) == ("0.005", "1e-3", "42")


def test_parse_proc_args_riga_non_pertinente_ritorna_none():
    assert parse_proc_args("12345 ssh-agent qualcosa") is None


def test_parse_proc_args_argomenti_mancanti_ritorna_none():
    cmdline = "12345 python tools/dae_entropy_contam.py train --seed 42"
    assert parse_proc_args(cmdline) is None


# ---- classify_job ----

def test_classify_job_json_presente_e_processo_vivo_e_done():
    assert classify_job(has_json=True, has_live_proc=True) == "DONE"


def test_classify_job_json_presente_processo_morto_e_done():
    assert classify_job(has_json=True, has_live_proc=False) == "DONE"


def test_classify_job_no_json_processo_vivo_e_run():
    assert classify_job(has_json=False, has_live_proc=True) == "RUN"


def test_classify_job_no_json_no_processo_e_terminated_no_json():
    assert classify_job(has_json=False, has_live_proc=False) == "TERMINATED_NO_JSON"


# ---- project_eta ----

def test_project_eta_pace_costante_proietta_correttamente():
    # 2 epoche in 200s -> pace 100s/epoca; mancano 98 epoche a cap 100
    eta = project_eta(start_ts=0.0, now_ts=200.0, epoch_done=2, epoch_cap=100)
    assert eta == 200.0 + 100.0 * 98


def test_project_eta_nessuna_epoca_ritorna_none():
    assert project_eta(start_ts=0.0, now_ts=50.0, epoch_done=0, epoch_cap=100) is None


def test_project_eta_gia_al_cap_ritorna_now():
    assert project_eta(start_ts=0.0, now_ts=500.0, epoch_done=100, epoch_cap=100) == 500.0


def test_project_eta_oltre_cap_ritorna_now():
    assert project_eta(start_ts=0.0, now_ts=500.0, epoch_done=150, epoch_cap=100) == 500.0


# ---- historical_sec_total ----

def test_historical_sec_total_mediana_min_max(tmp_path):
    d = tmp_path / "rate_0.005" / "lr_1e-4"
    d.mkdir(parents=True)
    for i, sec in enumerate([100.0, 200.0, 300.0]):
        (d / f"seed_{i}.json").write_text(json.dumps({"sec_total": sec}))
    paths = list(tmp_path.glob("rate_*/lr_*/seed_*.json"))
    stats = historical_sec_total(paths)
    assert stats == {"n": 3, "median": 200.0, "min": 100.0, "max": 300.0}


def test_historical_sec_total_esclude_pilota_kub(tmp_path):
    d_vps = tmp_path / "rate_0.005" / "lr_1e-4"
    d_vps.mkdir(parents=True)
    (d_vps / "seed_0.json").write_text(json.dumps({"sec_total": 100.0}))
    d_pilota = tmp_path / "rate_0.005" / "lr_0.002071"
    d_pilota.mkdir(parents=True)
    (d_pilota / "seed_0.json").write_text(json.dumps({"sec_total": 5.0}))
    paths = list(tmp_path.glob("rate_*/lr_*/seed_*.json"))
    stats = historical_sec_total(paths, exclude_substrings=("lr_0.002071",))
    assert stats["n"] == 1
    assert stats["median"] == 100.0


def test_historical_sec_total_nessun_json_ritorna_n_zero(tmp_path):
    stats = historical_sec_total([])
    assert stats == {"n": 0, "median": None, "min": None, "max": None}


def test_historical_sec_total_ignora_json_senza_sec_total(tmp_path):
    d = tmp_path / "rate_0.005" / "lr_1e-4"
    d.mkdir(parents=True)
    (d / "seed_0.json").write_text(json.dumps({"other_key": 1}))
    paths = list(tmp_path.glob("rate_*/lr_*/seed_*.json"))
    stats = historical_sec_total(paths)
    assert stats["n"] == 0


# ---- parse_collect_output ----

def test_parse_collect_output_un_job_run_con_errore_benigno():
    text = "\n".join([
        "FILE:runs/dae/entropy_contam/rate_0.005/lr_1e-3/seed_42.log",
        "START:I0000 00:00:1000.0",
        "ERR:oneDNN custom operations are on. floating-point round-off errors",
        "EPOCH 2/100 best_ap=0.42348 @ep0 H_L=8.1931",
        "JSON:RUN",
        "===PROCS===",
        "999 python tools/dae_entropy_contam.py train --seed 42 --rate 0.005 --lr 1e-3",
    ])
    jobs, procs = parse_collect_output(text)
    assert len(jobs) == 1
    job = jobs[0]
    assert job["path"] == "runs/dae/entropy_contam/rate_0.005/lr_1e-3/seed_42.log"
    assert job["start_raw"] == "I0000 00:00:1000.0"
    assert job["json_done"] is False
    assert "EPOCH 2/100" in job["epoch_line"]
    assert len(procs) == 1
    assert "seed 42" in procs[0]


def test_parse_collect_output_due_job_uno_done():
    text = "\n".join([
        "FILE:a/seed_1.log",
        "START:",
        "EPOCH 1/100 best_ap=0.1 @ep0 H_L=1.0",
        "JSON:DONE",
        "FILE:a/seed_2.log",
        "START:I0000 00:00:5.0",
        "EPOCH 1/100 best_ap=0.2 @ep0 H_L=2.0",
        "JSON:RUN",
        "===PROCS===",
    ])
    jobs, procs = parse_collect_output(text)
    assert len(jobs) == 2
    assert jobs[0]["json_done"] is True
    assert jobs[1]["json_done"] is False
    assert jobs[1]["start_raw"] == "I0000 00:00:5.0"
    assert procs == []


def test_parse_collect_output_nessun_job():
    jobs, procs = parse_collect_output("===PROCS===\n123 qualcosa")
    assert jobs == []
    assert procs == ["123 qualcosa"]


# ---- build_remote_cmd ----

def test_build_remote_cmd_contiene_base_dir_e_marker_procs():
    cmd = build_remote_cmd("~/tesi/repov6/runs/dae/entropy_contam")
    assert "~/tesi/repov6/runs/dae/entropy_contam" in cmd
    assert "===PROCS===" in cmd
    assert "pgrep -af 'dae_entropy_contam.py train'" in cmd
