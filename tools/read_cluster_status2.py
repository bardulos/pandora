#!/usr/bin/env python3
# TAG: DIAGNOSTICA-CLUSTER | 2026-07-13 | stato job + ETA (importa read_cluster_status; testato) | vedi docs/refactoring_censimento.md
"""tools/read_cluster_status2.py — come read_cluster_status.py, con ETA e rilevazione
run terminate/VPS spente. NON USA gdb, NON tocca i processi. Solo lettura via SSH.

Differenze rispetto a read_cluster_status.py (che resta invariato, RIUSABILE):
- reachability parallela sugli host candidati, host spenti riportati esplicitamente
  (non silenziati come "nessun job trovato");
- classificazione per job: DONE (JSON presente) / RUN (processo vivo, nessun JSON) /
  TERMINATED_NO_JSON (log presente, nessun JSON, nessun processo vivo corrispondente
  -> crash o kill);
- filtro dei falsi-positivi benigni nei log (oneDNN round-off, assenza CUDA) quando si
  cercano errori reali;
- ETA per job (dal timestamp di avvio TF embedded nel log + l'ultima epoca registrata)
  ed ETA di batch (= max delle ETA dei job ancora RUN, il batch finisce col job più lento);
- riferimento incrociato: mediana/min/max di sec_total dai JSON storici locali già
  completati (stessa topologia di concorrenza), per lr comparabili.

Uso: python tools/read_cluster_status2.py [--hosts nodo1,nodo2] [--base-dir ...] [--local-root ...]
"""
import argparse
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from read_cluster_status import REMOTE_BASE, VPS_HOSTS, parse_epoch_line, ssh_one_cmd  # noqa: E402

_START_TS_RE = re.compile(r"I0000 00:00:(\d+\.\d+)")
_ERROR_RE = re.compile(r"error|traceback|killed|oom", re.IGNORECASE)
_BENIGN_SUBSTRINGS = (
    "cudart_stub",
    "cuda_platform",
    "cuInit",
    "oneDNN custom operations",
    "floating-point round-off",
)


def parse_start_ts(log_text):
    """Primo timestamp Unix 'I0000 00:00:<ts>' nel testo (avvio del processo TF)."""
    if not log_text:
        return None
    m = _START_TS_RE.search(log_text)
    if not m:
        return None
    return float(m.group(1))


def is_benign_line(line):
    return any(p in line for p in _BENIGN_SUBSTRINGS)


def filter_real_errors(lines):
    return [l for l in lines if _ERROR_RE.search(l) and not is_benign_line(l)]


def parse_proc_args(cmdline):
    """(rate, lr, seed) dagli argomenti --rate/--lr/--seed di una riga `pgrep -af`."""
    if "dae_entropy_contam.py train" not in cmdline:
        return None

    def grab(flag):
        m = re.search(rf"--{flag}\s+(\S+)", cmdline)
        return m.group(1) if m else None

    rate, lr, seed = grab("rate"), grab("lr"), grab("seed")
    if rate is None or lr is None or seed is None:
        return None
    return (rate, lr, seed)


def classify_job(has_json, has_live_proc):
    if has_json:
        return "DONE"
    if has_live_proc:
        return "RUN"
    return "TERMINATED_NO_JSON"


def project_eta(start_ts, now_ts, epoch_done, epoch_cap):
    """Unix ts di fine proiettata, o None se non c'è abbastanza segnale (epoch_done<=0)."""
    if epoch_done <= 0:
        return None
    if epoch_done >= epoch_cap:
        return now_ts
    pace = (now_ts - start_ts) / epoch_done
    return now_ts + pace * (epoch_cap - epoch_done)


def historical_sec_total(json_paths, exclude_substrings=()):
    """Statistiche di sec_total sui JSON locali già completati (nessuna rete)."""
    import json as _json

    vals = []
    for p in json_paths:
        p_str = str(p)
        if any(s in p_str for s in exclude_substrings):
            continue
        try:
            d = _json.loads(Path(p).read_text())
        except Exception:
            continue
        st = d.get("sec_total")
        if st:
            vals.append(st)
    if not vals:
        return {"n": 0, "median": None, "min": None, "max": None}
    return {"n": len(vals), "median": statistics.median(vals), "min": min(vals), "max": max(vals)}


def check_reachable(hosts, timeout=5):
    """SSH reachability in parallelo: {host: bool}."""

    def probe(h):
        try:
            r = subprocess.run(
                ["ssh", "-o", f"ConnectTimeout={timeout}", "-o", "StrictHostKeyChecking=no", h, "echo OK"],
                capture_output=True, text=True, timeout=timeout + 3,
            )
            return h, (r.returncode == 0 and "OK" in r.stdout)
        except Exception:
            return h, False

    if not hosts:
        return {}
    with ThreadPoolExecutor(max_workers=len(hosts)) as ex:
        return dict(ex.map(probe, hosts))


def build_remote_cmd(base_dir):
    return (
        f"for f in $(find {base_dir} -name 'seed_*.log' -size +0c 2>/dev/null); do "
        f"  echo \"FILE:$f\"; "
        f"  echo \"START:$(grep -m1 -o 'I0000 00:00:[0-9.]*' \"$f\" 2>/dev/null)\"; "
        f"  grep -iE 'error|traceback|killed|oom' \"$f\" 2>/dev/null | sed 's/^/ERR:/'; "
        f"  grep 'EPOCH ' \"$f\" 2>/dev/null | tail -1; "
        f"  j=\"${{f%.log}}.json\"; "
        f"  test -f \"$j\" && echo 'JSON:DONE' || echo 'JSON:RUN'; "
        f"done; "
        f"echo '===PROCS==='; "
        f"pgrep -af 'dae_entropy_contam.py train' 2>/dev/null"
    )


def parse_collect_output(text):
    """Spacchetta l'output del comando remoto in (job_records, proc_lines)."""
    jobs = []
    procs = []
    current_path = None
    current_start_raw = ""
    current_errs = []
    current_epoch = ""
    in_procs = False
    for raw in text.split("\n"):
        line = raw.strip()
        if line == "===PROCS===":
            in_procs = True
            continue
        if in_procs:
            if line:
                procs.append(line)
            continue
        if line.startswith("FILE:"):
            current_path = line[5:]
            current_start_raw = ""
            current_errs = []
            current_epoch = ""
        elif line.startswith("START:"):
            current_start_raw = line[6:]
        elif line.startswith("ERR:"):
            current_errs.append(line[4:])
        elif line.startswith("EPOCH"):
            current_epoch = line
        elif line.startswith("JSON:"):
            jobs.append({
                "path": current_path,
                "start_raw": current_start_raw,
                "errs": list(current_errs),
                "epoch_line": current_epoch,
                "json_done": line[5:] == "DONE",
            })
    return jobs, procs


def collect_from_vps(host, base_dir):
    raw = ssh_one_cmd(host, build_remote_cmd(base_dir), timeout=20)
    if not raw.strip():
        return [], []
    return parse_collect_output(raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hosts", default=None, help="comma-separated, default: tutti i VPS noti")
    ap.add_argument("--base-dir", default=REMOTE_BASE)
    ap.add_argument("--local-root", default="runs/dae/entropy_contam")
    ap.add_argument("--epoch-cap", type=int, default=100)
    ap.add_argument("--exclude-historical", default="lr_0.002071,lr_0.0002",
                     help="substring da escludere dal riferimento storico sec_total (pilota workstation)")
    a = ap.parse_args()

    hosts = a.hosts.split(",") if a.hosts else list(VPS_HOSTS)
    reach = check_reachable(hosts)
    up_hosts = [h for h in hosts if reach.get(h)]
    down_hosts = [h for h in hosts if not reach.get(h)]

    if down_hosts:
        print(f"VPS non raggiungibili (escluse dalla scansione): {', '.join(down_hosts)}")
    if not up_hosts:
        print("Nessuna VPS raggiungibile.")
        return

    now_ts = time.time()
    all_jobs = []
    for host in up_hosts:
        job_lines, procs = collect_from_vps(host, a.base_dir)
        for jl in job_lines:
            path = jl["path"] or ""
            m = re.search(r"rate_([^/]+)/lr_([^/]+)/seed_(\d+)\.log", path)
            if m:
                rate, lr, seed = m.group(1), m.group(2), m.group(3)
            else:
                ms = re.search(r"seed_(\d+)\.log", path)
                rate, lr, seed = "?", "?", ms.group(1) if ms else "?"

            has_json = jl["json_done"]
            has_proc = any(parse_proc_args(p) == (rate, lr, seed) for p in procs)
            status = classify_job(has_json, has_proc)
            real_errs = filter_real_errors(jl["errs"])
            start_ts = parse_start_ts(jl["start_raw"])
            parsed_epoch = parse_epoch_line(jl["epoch_line"])
            epoch_done = parsed_epoch[0] if parsed_epoch else 0

            eta = None
            if status == "RUN" and start_ts:
                eta = project_eta(start_ts, now_ts, epoch_done, a.epoch_cap)

            all_jobs.append({
                "host": host, "rate": rate, "lr": lr, "seed": seed,
                "epoch": f"{parsed_epoch[0]}/{parsed_epoch[1]}" if parsed_epoch else "?",
                "best_ap": f"{parsed_epoch[2]:.5f}" if parsed_epoch else "?",
                "H_L": f"{parsed_epoch[4]:.4f}" if parsed_epoch else "?",
                "status": status, "eta": eta, "n_real_err": len(real_errs),
            })

    if not all_jobs:
        print("Nessun job trovato sulle VPS raggiungibili.")
        return

    print(f"{'host':<6} {'lr':<12} {'rate':<7} {'seed':<5} {'epoch':<9} {'best_ap':<9} "
          f"{'H_L':<8} {'stato':<18} {'ETA':<6} {'err'}")
    print("-" * 92)
    for r in sorted(all_jobs, key=lambda x: (x["lr"], x["rate"], x["seed"])):
        eta_str = datetime.fromtimestamp(r["eta"]).strftime("%H:%M") if r["eta"] else "--"
        err_str = str(r["n_real_err"]) if r["n_real_err"] else ""
        print(f"{r['host']:<6} {r['lr']:<12} {r['rate']:<7} {r['seed']:<5} {r['epoch']:<9} "
              f"{r['best_ap']:<9} {r['H_L']:<8} {r['status']:<18} {eta_str:<6} {err_str}")

    n_done = sum(1 for r in all_jobs if r["status"] == "DONE")
    n_run = sum(1 for r in all_jobs if r["status"] == "RUN")
    n_term = sum(1 for r in all_jobs if r["status"] == "TERMINATED_NO_JSON")
    n_err = sum(1 for r in all_jobs if r["n_real_err"])
    print(f"\nTotale: {len(all_jobs)} job — {n_done} DONE, {n_run} RUN, {n_term} TERMINATED_NO_JSON")
    if n_err:
        print(f"*** ATTENZIONE: {n_err} job con errori reali nei log (non oneDNN/cuInit) ***")

    etas = [r["eta"] for r in all_jobs if r["eta"]]
    if etas:
        batch_eta = max(etas)
        print(f"ETA di batch (job più lento tra i RUN): {datetime.fromtimestamp(batch_eta).strftime('%H:%M')}")

    excl = tuple(s for s in a.exclude_historical.split(",") if s)
    json_paths = list(Path(a.local_root).glob("rate_*/lr_*/seed_*.json"))
    hist = historical_sec_total(json_paths, exclude_substrings=excl)
    if hist["n"]:
        print(f"Riferimento storico locale (sec_total, n={hist['n']}, esclusi {excl}): "
              f"mediana={hist['median']/3600:.2f}h min={hist['min']/3600:.2f}h max={hist['max']/3600:.2f}h")


if __name__ == "__main__":
    main()
