#!/usr/bin/env bash
# bench_run.sh — measures throughput and latency with micro-batches from the static nProbe sample.
# Cycles the base CSV, runs infer.py --bench and collects RSS with GNU time. See BENCH_README.txt.
#
# Usage: bash bench_run.sh <arch-label> [k-flows] [collection-dir]
#   <arch-label>       machine name
#   [k-flows]          thousands of flows (default 100)
#   [collection-dir]   JSON output (default: <repository root>/runs/wp10_bench/multi_arch)
set -euo pipefail

ARCH="${1:?uso: bash bench_run.sh <etichetta-arch> [k-flussi] [dir-di-raccolta]}"
KFLOWS="${2:-100}"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG="$(cd "$DIR/../.." && pwd)"
OUT="${3:-$PKG/runs/wp10_bench/multi_arch}"
PY="$PKG/infer_venv/bin/python"
MODEL="unsw"                                                  # consistent with the base CSV (unsw_bench_*)
NREP=2
TARGET=$(( KFLOWS * 1000 ))
# infer.py picks the BLAS default; OPENBLAS_NUM_THREADS can override it.

command -v /usr/bin/time >/dev/null || { echo "ERRORE: manca /usr/bin/time (GNU time). Installa: apt install time"; exit 1; }
[ -x "$PY" ] || { echo "ERRORE: infer_venv assente. Installa il venv di inferenza: bash install.sh infer"; exit 1; }

CSV="$(ls -S "$DIR"/*.csv 2>/dev/null | head -1 || true)"
[ -n "$CSV" ] || { echo "ERRORE: nessun CSV di benchmark in $DIR"; exit 1; }

mkdir -p "$OUT"
RIEP="$OUT/SUMMARY_${ARCH}.csv"
# Writes the header only on creation; the repetitions accumulate.
[ -f "$RIEP" ] || echo "arch,k_flussi,rep,blas,throughput_fl_s,throughput_gbps,rss_MB,wall_totale_s,wall_processing_s,coldstart_s" > "$RIEP"

# Resumes from the first free repetition, without overwriting previous measurements.
BASE=0
while [ -f "$OUT/${ARCH}_${KFLOWS}k_rep$((BASE + 1)).json" ]; do BASE=$((BASE + 1)); done
[ "$BASE" -gt 0 ] && echo "  (trovate $BASE ripetizioni precedenti: le nuove si aggiungono da rep$((BASE + 1)))"

echo "== bench '$ARCH' : base $(basename "$CSV") | ${TARGET} flussi in finestre VARIABILI (simula il live) | modello $MODEL | BLAS=${OPENBLAS_NUM_THREADS:-<default di infer.py>} =="
for I in $(seq 1 "$NREP"); do
    REP=$((BASE + I))
    JSON="$OUT/${ARCH}_${KFLOWS}k_rep${REP}.json"
    TLOG="$OUT/.time_${ARCH}_${KFLOWS}k_rep${REP}.txt"
    /usr/bin/time -v "$PY" "$PKG/infer.py" --batch "$CSV" --model "$MODEL" \
        --bench --bench-target "$TARGET" --bench-out "$JSON" --bench-arch "$ARCH" \
        --alert-log /dev/null >/dev/null 2> "$TLOG"
    # Peak RSS (kbytes) and total wall time (h:mm:ss or m:ss.ss) from GNU time
    RSS_KB=$(awk -F': ' '/Maximum resident set size/{print $2}' "$TLOG")
    WALL=$(awk -F': ' '/Elapsed \(wall clock\)/{print $2}' "$TLOG")
    read -r TPUT GBPS WPROC RSS_MB WTOT COLD BLAS < <("$PY" - "$JSON" "$RSS_KB" "$WALL" <<'PY'
import json, sys
j, rss_kb, wall = sys.argv[1], float(sys.argv[2]), sys.argv[3]
d = json.load(open(j))
wtot = sum(float(x) * 60**i for i, x in enumerate(reversed(wall.split(":"))))
wproc = float(d["wall_s"])
print(d["throughput_flows_per_sec"], d["throughput_gbps"], round(wproc, 3),
      round(rss_kb / 1024, 1), round(wtot, 3), round(wtot - wproc, 3), d.get("blas_threads", "?"))
PY
)
    echo "$ARCH,$KFLOWS,$REP,$BLAS,$TPUT,$GBPS,$RSS_MB,$WTOT,$WPROC,$COLD" >> "$RIEP"
    echo "  ${KFLOWS}k rep${REP}: ${TPUT} fl/s (${GBPS} Gbit/s) | BLAS ${BLAS} | RSS ${RSS_MB} MB | cold ${COLD}s"
done
echo
echo "riepilogo tabellare : $RIEP"
echo "JSON per i grafici  : $OUT/${ARCH}_*.json"
# plot_bench.py uses matplotlib/seaborn -> it runs in train_venv, NOT in infer_venv (numpy-only).
echo "grafici             : $PKG/train_venv/bin/python $PKG/plot_bench.py --bench-dir $OUT --output $OUT/plots"
