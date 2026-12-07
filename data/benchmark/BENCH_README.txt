================================================================================
MULTI-MACHINE BENCH KIT — measuring inference throughput on several machines
================================================================================
Purpose: run the SAME measurement sequence, identical, on every physical machine,
and collect the results in a comparable format. No change to the runtime:
only infer.py --bench (produces the JSON files) and /usr/bin/time (captures the RSS) are combined.

The number that matters is the DEPLOY throughput (--bench off). --bench PAYS for the
instrumentation: the per-step breakdown in the JSON is instrumented, while the JSON's
throughput_flows_per_sec is still the right measure for comparing machines (they all pay the same).


--------------------------------------------------------------------------------
0. WHAT THE NEW MACHINE NEEDS
--------------------------------------------------------------------------------
  - python3.12: inference is SINGLE-PROCESS with a single Python thread; the parallelism is
    inside BLAS (OpenBLAS) on the matmuls. No free-threaded runtime is required.
  - /usr/bin/time (GNU time):  apt install time     (needed for the peak RSS)
  - network, only for install.sh (it downloads numpy into the venv).
  - For the PLOTS python3.12 + train_venv (matplotlib/seaborn) are also needed: optional,
    the plots can be drawn on ONE machine only, collecting all the JSON files there.


--------------------------------------------------------------------------------
1. CARRYING THE PACKAGE TO THE NEW MACHINE
--------------------------------------------------------------------------------
On the source machine, from the repository root:

  tar -czf ../nids_bench_kit.tar.gz \
      --exclude='./.git' --exclude='./infer_venv' --exclude='./train_venv' \
      --exclude='./data/inference' --exclude='./data/training' \
      --exclude='./models/experimental' \
      --exclude='./sniffing' --exclude='__pycache__' \
      --exclude='./alert.log' \
      --exclude='./models/production/lan_contaminated' \
      .

What goes in (~30 MB): the scripts (infer.py, plot_bench.py, main.py, train.py, install.sh),
models/production/ (cse, cse_e2e, unsw), data/benchmark/ (the bench CSVs + this kit).
What does NOT go in: the venvs (they are reinstalled), the large test sets, the training
datasets, the experimental models, and ANY leftover of the local traffic (alert.log, the
lan_contaminated model, the capture counts): the kit must not carry LAN data to third-party
machines. Copy the tar to the new machine and extract it:

  mkdir nids_bench_kit && tar -xzf nids_bench_kit.tar.gz -C nids_bench_kit
  cd nids_bench_kit


--------------------------------------------------------------------------------
2. INSTALLING ONLY THE INFERENCE VENV
--------------------------------------------------------------------------------
  bash install.sh infer

Creates infer_venv (Python 3.12 + numpy) INSIDE the package folder. It does NOT install the
training venv (not needed for the benchmark). Idempotent: if infer_venv is already there, it is
not recreated.


--------------------------------------------------------------------------------
3. RUNNING THE STANDARDISED MEASUREMENT
--------------------------------------------------------------------------------
  bash data/benchmark/bench_run.sh <machine-label>

<machine-label> = an agreed name, e.g. "ws-zen3", "laptop-i7", "$(hostname)-$(arch)".
Use the same convention on all machines: that label ends up in the "arch" field
of the JSON and in the file names.

What it measures, on the largest bench CSV in this folder (today unsw_bench_50k.csv,
picked automatically as the largest available), repeated twice:
  - steady-state throughput (flows/s, Gbit/s)    <- from the infer.py --bench JSON
  - peak RSS                                     <- /usr/bin/time -v
  - cold start (numpy import + weight loading)   <- total wall time minus processing wall time

Output (by default in runs/wp10_bench/multi_arch/ under the repository root; it can be
overridden with the 3rd argument — the 2nd argument is the number of thousands of flows,
default 100):
  - <arch>_<K>k_rep<R>.json   one JSON per run (the format plot_bench.py consumes), with K = thousands
                              of flows requested
  - SUMMARY_<arch>.csv         table: arch,k_flussi,rep,blas,throughput_fl_s,throughput_gbps,
                               rss_MB,wall_totale_s,wall_processing_s,coldstart_s
                               (k_flussi = thousands of flows, wall_totale_s = total wall time;
                               the column names are set by bench_run.sh)
  - .time_*.txt                raw GNU time output (auxiliary, can be ignored)

THE REPETITIONS ACCUMULATE. Re-running the same benchmark with the SAME label adds the new
measurements (rep3, rep4, ...) instead of overwriting rep1/rep2, and the SUMMARY is
appended to. plot_bench.py averages all the repetitions it finds, so repeating a point
tightens the estimate. (Until 2026-07-20 re-runs overwrote: out of 8 measurements per point
only 2 survived.)

HOW MANY BLAS THREADS. The script does NOT decide it: it inherits the infer.py default, so the
benchmark measures by construction the same configuration the deploy will use. To explore other
values, prefix the variable:

  for T in 1 2 4 6 8 12 16; do
      OPENBLAS_NUM_THREADS=$T bash bench_run.sh "$(hostname)-${T}T" 100 /tmp/sweep
  done

The value actually used ends up in the JSON (blas_threads field) and in the "blas" column of the
summary, so a measurement is never ambiguous. Reference sweep on the workstation (8 physical cores,
8 measurements per point), 2026-07-20: plateau between 4 and 6 threads, 30% drop beyond 8 —
that is, as soon as OpenBLAS has to use the hyper-threading siblings.

Repeat on the other machines, collecting ALL the JSON files in the SAME folder
(copy the JSON files of the other machines into the single collection dir).


--------------------------------------------------------------------------------
4. PLOTS
--------------------------------------------------------------------------------
On ONE machine that has train_venv (matplotlib/seaborn), with all the JSON files collected
in the single dir:

  train_venv/bin/python plot_bench.py --bench-dir <collection-dir> --output <collection-dir>/plots

It produces, FOR EACH machine (arch):
  - <arch>_throughput.png          throughput bars per configuration (dataset, mode)
  - <arch>_memory.png              peak RSS bars per configuration
  - <arch>_<mode>_latency.png      per-step latency boxplot (where the time goes)


--------------------------------------------------------------------------------
5. COMPARISON ACROSS MACHINES
--------------------------------------------------------------------------------
With the JSON files of >=2 machines in the same dir, plot_bench.py ALSO produces the
side-by-side COMPARISON figures:

  multiarch_comparison_throughput.png  bars grouped by configuration, one bar per machine,
                                       repetitions averaged.
  multiarch_comparison_memory.png      peak RSS, one bar per machine.
  multiarch_comparison_latency.png     total latency per flow, one boxplot per machine.

With a single machine the comparison is not generated (its <arch>_throughput.png is enough). In
addition, the comparative table is immediate by joining the SUMMARY_<arch>.csv files (same schema for
all machines): throughput, RSS, cold start, machine by machine.

Note: the plot titles and axis labels are written by plot_bench.py, in Italian.
