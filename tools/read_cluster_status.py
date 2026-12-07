#!/usr/bin/env python3
# TAG: DIAGNOSTICA-CLUSTER | 2026-07-13 | stato job EntropyStop via SSH | vedi docs/refactoring_censimento.md
"""tools/read_cluster_status.py — raccoglie lo stato dei job EntropyStop da tutte le VPS via SSH.
NON USA gdb, NON tocca i processi. Legge solo l'ultima riga EPOCH dai file di log.

Uso: python tools/read_cluster_status.py [--base-dir runs/dae/entropy_contam]

Ottimizzato: 1 SSH per VPS (non 17). Tutto in batch via shell remota.
"""
import subprocess, re, argparse, sys
from pathlib import Path

VPS_HOSTS = ["nodo1", "nodo2", "nodo3", "nodo4", "nodo5"]
REMOTE_BASE = "~/tesi/repov6/runs/dae/entropy_contam"

def ssh_one_cmd(host, cmd, timeout=15):
    try:
        r = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=no", host, cmd],
            capture_output=True, text=True, timeout=timeout
        )
        return r.stdout
    except (subprocess.TimeoutExpired, Exception):
        return ""

def parse_epoch_line(line):
    m = re.search(r'EPOCH\s+(\d+)/(\d+)\s+best_ap=([\d.]+)\s+@ep(\d+)\s+H_L=([\d.]+)', line)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), float(m.group(3)), int(m.group(4)), float(m.group(5))

def collect_from_vps(host, base_dir):
    # UNA sola SSH: find + grep + test per ogni file, tutto in batch
    remote = (
        f"for f in $(find {base_dir} -name 'seed_*.log' -size +0c 2>/dev/null); do "
        f"  echo \"FILE:$f\"; "
        f"  grep 'EPOCH ' \"$f\" 2>/dev/null | tail -1; "
        f"  j=\"${{f%.log}}.json\"; "
        f"  test -f \"$j\" && echo 'JSON:DONE' || echo 'JSON:RUN'; "
        f"done"
    )
    out = ssh_one_cmd(host, remote, timeout=15)
    if not out.strip():
        return []

    results = []
    current_path = None
    current_epoch = ""
    current_json = ""
    for line in out.split("\n"):
        line = line.strip()
        if line.startswith("FILE:"):
            current_path = line[5:]
        elif line.startswith("JSON:"):
            current_json = line[5:]
            # finalize this entry
            if current_path:
                m = re.search(r'rate_([^/]+)/lr_([^/]+)/seed_(\d+)\.log', current_path)
                if m:
                    rate, lr, seed = m.group(1), m.group(2), m.group(3)
                else:
                    ms = re.search(r'seed_(\d+)\.log', current_path)
                    rate, lr, seed = "?", "?", ms.group(1) if ms else "?"
                parsed = parse_epoch_line(current_epoch)
                results.append({
                    "host": host, "rate": rate, "lr": lr, "seed": seed,
                    "epoch": f"{parsed[0]}/{parsed[1]}" if parsed else "?",
                    "best_ap": f"{parsed[2]:.5f}" if parsed else "?",
                    "best_ep": str(parsed[3]) if parsed else "?",
                    "H_L": f"{parsed[4]:.4f}" if parsed else "?",
                    "json_done": current_json == "DONE",
                })
        elif line.startswith("EPOCH"):
            current_epoch = line
    return results

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default=REMOTE_BASE)
    ap.add_argument("--host", default=None)
    a = ap.parse_args()

    hosts = [a.host] if a.host else VPS_HOSTS
    all_results = []
    for host in hosts:
        results = collect_from_vps(host, a.base_dir)
        all_results.extend(results)
        if not results:
            print(f"{host}: nessun job trovato")

    if not all_results:
        print("Nessun job trovato.")
        return

    print(f"{'host':<6} {'lr':<8} {'rate':<6} {'seed':<5} {'epoch':<10} {'best_ap':<10} {'@ep':<5} {'H_L':<8} {'JSON'}")
    print("-" * 72)
    for r in sorted(all_results, key=lambda x: (x.get("lr",""), x.get("rate",""), x.get("seed",""))):
        done = "OK" if r['json_done'] else "--"
        print(f"{r['host']:<6} {r['lr']:<8} {r['rate']:<6} {r['seed']:<5} {r['epoch']:<10} {r['best_ap']:<10} {r['best_ep']:<5} {r['H_L']:<8} {done}")

    n_total = len(all_results)
    n_done = sum(1 for r in all_results if r['json_done'])
    print(f"\nTotale: {n_total} job — {n_done} completati, {n_total - n_done} in training")

if __name__ == "__main__":
    main()
