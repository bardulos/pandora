#!/usr/bin/env python3
"""Plot offline the benchmark JSON files produced by infer.py --bench.

Usage:
    python plot_bench.py                          # all the benches in benchmarks/
    python plot_bench.py --arch Ryzen             # a single architecture
    python plot_bench.py --output plots/          # PNG dir (default plots/)
"""
import argparse
import glob
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", rc={"axes.axisbelow": True, "axes.grid.axis": "y", "figure.dpi": 120})

# Order of the @timed functions and of the total step.
STEP_ORDER = ["csv_to_features", "forward_dae", "compute_scores_fused",
              "apply_fusion", "emit_alerts", "total"]
STEP_LABELS = {
    "csv_to_features": "preprocessing",
    "forward_dae": "dae",
    "compute_scores_fused": "classificatore",
    "apply_fusion": "fusione",
    "emit_alerts": "alert",
    "total": "totale",
}


# Local style, to keep the package self-contained.
DPI = 600
BOX_FACE, BOX_EDGE = "#cfe0f3", "#33567a"

# Categorical palette of the architectures (the machines compared). It does not reuse the colours of
# the methods (DAE/PA/AND/fused) of the project's other figures, so as not to give already "reserved"
# colours a second meaning.
# Why seaborn's "colorblind" (derived from Okabe-Ito) and not the project family:
# the latter fails the check beyond two series (green #2ca02c and orange #ff7f0e at DeltaE 0.7 under protanopia,
# i.e. the same colour for anyone who cannot tell red from green). This one passes at 4-5 series; the
# numeric labels on the bars remain as a secondary encoding, never colour alone.
# Colours 0, 1, 2 and 4 of seaborn's "colorblind" palette (excluding #D55E00, close to the orange
# #DE8F05). Among the built-in palettes it is the only one that passes the check at 4 series (deep, muted and Set2
# fail: two oranges or two greens indistinguishable even with normal vision).
ARCH_COLORS = ["#0173B2", "#DE8F05", "#029E73", "#CC78BC"]
UNA_SERIE = "#0173B2"


def _rifinisci_barre(bars, spessore=0.8):
    """Outline the bars with a thin edge darker than the fill."""
    for b in bars:
        r, g, bl, _ = b.get_facecolor()
        b.set_linewidth(spessore)
        b.set_edgecolor((r * 0.72, g * 0.72, bl * 0.72, 1.0))


def _colore_arch(i):
    """Return the colour of the architecture in throughput order."""
    return ARCH_COLORS[i % len(ARCH_COLORS)]


def _asse_gemello_gbps(ax, coppie):
    """Add the Gbit/s axis only if the conversion factor is common to all bars."""
    ratti = [g / t for t, g in coppie if t > 0 and g > 0]
    if not ratti:
        return False
    if max(ratti) / min(ratti) > 1.01:                # beyond 1%: different bytes/flow across datasets
        print("  nota: dataset con byte/flusso diversi -> niente asse Gbit/s (sarebbe valido per uno solo)")
        return False
    k = sum(ratti) / len(ratti)
    lo, hi = ax.get_ylim()
    ax2 = ax.twinx()
    ax2.set_ylim(lo * k, hi * k)
    ax2.set_ylabel("throughput di rete (Gbit/s)")
    ax2.grid(False)
    return True


def _step_label(s):
    return STEP_LABELS.get(s, s)


def load_runs(bench_dir, arch_filter=None):
    runs = []
    for f in sorted(glob.glob(str(Path(bench_dir) / "**" / "*.json"), recursive=True)):
        try:
            with open(f) as fh:
                d = json.load(fh)
        except (json.JSONDecodeError, OSError) as e:
            print(f"WARN: skip {f}: {e}")
            continue
        d["_arch"] = d.get("arch", Path(f).parent.name)
        d["_file"] = f
        if arch_filter and d["_arch"] != arch_filter:
            continue
        runs.append(d)
    return runs


def plot_throughput_bars(arch, runs, out_dir):
    """Compare throughput per configuration, averaging the repetitions."""
    agg = {}
    for r in runs:
        a = agg.setdefault((r.get("dataset", "?"), r.get("mode", "?")), {"tput": [], "gbps": []})
        a["tput"].append(r.get("throughput_flows_per_sec", 0))
        a["gbps"].append(r.get("throughput_gbps", 0))
    configs = sorted(agg)
    n = len(configs)
    tput = [statistics.mean(agg[c]["tput"]) for c in configs]
    gbps = [statistics.mean(agg[c]["gbps"]) for c in configs]
    fig, ax = plt.subplots(figsize=(max(6.0, 2.4 * n + 3.0), 5.0))
    bars = ax.bar(range(n), tput, width=min(0.5, 0.16 * n + 0.2), color=UNA_SERIE)
    _rifinisci_barre(bars)
    ax.set_xticks(range(n))
    ax.set_xticklabels([f"{ds} · Mod {m}" for ds, m in configs], fontsize=9)
    ax.set_xlim(-0.75, n - 0.25)
    ax.set_ylabel("throughput (flussi/s)")
    ax.set_ylim(0, (max(tput) * 1.14) if tput else 1.0)
    ax.grid(axis="y", alpha=0.3)
    for i, b in enumerate(bars):
        if tput[i] > 0:
            ax.annotate(f"{tput[i]:,.0f} fl/s  ·  {gbps[i]:.2f} Gbit/s",
                        (b.get_x() + b.get_width() / 2, tput[i]), textcoords="offset points",
                        xytext=(0, 4), ha="center", va="bottom", fontsize=9, fontweight="bold")
    _asse_gemello_gbps(ax, list(zip(tput, gbps)))
    ax.set_title(f"Throughput deploy (simula il live) — {arch}")
    fig.tight_layout()
    fig.savefig(Path(out_dir) / f"{arch}_throughput.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] {arch}_throughput.png")


def plot_memory_bars(arch, runs, out_dir):
    """Compare the mean peak RSS per configuration (JSONs without peak_rss_mb count as 0); no plot if it is missing everywhere."""
    agg = {}
    for r in runs:
        agg.setdefault((r.get("dataset", "?"), r.get("mode", "?")), []).append(r.get("peak_rss_mb", 0))
    configs = sorted(agg)
    rss = [statistics.mean(agg[c]) for c in configs]
    if not any(v > 0 for v in rss):
        return
    n = len(configs)
    labels = [f"{ds}\nMod {m}" for ds, m in configs]
    err = [(max(agg[c]) - min(agg[c])) / 2 for c in configs]
    fig, ax = plt.subplots(figsize=(max(5.0, 2.6 * n + 1.5), 5.0))
    bars = ax.bar(range(n), rss, width=min(0.5, 0.16 * n + 0.2), color=UNA_SERIE)
    _rifinisci_barre(bars)
    ax.set_xticks(range(n)); ax.set_xticklabels(labels, fontsize=9)
    ax.set_xlim(-0.75, n - 0.25)
    ax.set_ylabel("picco RSS (MB)"); ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, (max(rss) * 1.14) if rss else 1.0)
    for i, b in enumerate(bars):
        if rss[i] > 0:
            ax.annotate(f"{rss[i]:,.0f} MB", (b.get_x() + b.get_width() / 2, rss[i]),
                        textcoords="offset points", xytext=(0, 3), ha="center", va="bottom",
                        fontsize=9, fontweight="bold")
    ax.set_title(f"Picco memoria (RSS) — {arch}")
    fig.tight_layout()
    fig.savefig(Path(out_dir) / f"{arch}_memory.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] {arch}_memory.png")


def _whisker_top(samp):
    """Compute the upper whisker of the boxplot, excluding outliers beyond 1.5*IQR."""
    if len(samp) < 2:
        return max(samp) if samp else 1.0
    q1, _, q3 = statistics.quantiles(samp, n=4)
    hi = q3 + 1.5 * (q3 - q1)
    return max((x for x in samp if x <= hi), default=q3)


def _merge_latency(runs):
    """Merge the latency samples of the repetitions, per step."""
    merged = {}
    for r in runs:
        for s, v in r.get("latency_us", {}).items():
            merged.setdefault(s, []).extend(v.get("samples_us", []))
    return merged


def plot_latency_boxplot(arch, mode, dataset, latency, out_dir):
    """Show the latency distribution per step over the samples of the repetitions."""
    steps = [s for s in STEP_ORDER if s in latency]
    if [s for s in steps if s != "total"] == []:
        return
    data = [latency[s] for s in steps]
    if not any(data):
        return
    fig, ax = plt.subplots(figsize=(9.5, 5))
    bp = ax.boxplot(data, showfliers=False, patch_artist=True,
                    medianprops={"color": "black", "linewidth": 1.5})
    for patch in bp["boxes"]:
        patch.set_facecolor(BOX_FACE); patch.set_edgecolor(BOX_EDGE); patch.set_alpha(1.0)
    ax.set_xticks(range(1, len(steps) + 1))
    ax.set_xticklabels([_step_label(s) for s in steps], rotation=20, ha="right")
    ax.set_ylabel("Latenza (us / flusso)")
    ax.set_title(f"Latenza per step — {arch} · Mod {mode} · {dataset}")
    # Anchor the limit and the labels to the whisker, not to the outliers.
    tops = [_whisker_top(s) for s in data if s]
    gmax = max(tops, default=1.0)
    ax.set_ylim(top=gmax * 1.15)
    for i, samp in enumerate(data, start=1):
        if not samp:
            continue
        med = statistics.median(samp)
        ax.annotate(f"{med:.2f} us", (i, _whisker_top(samp)), textcoords="offset points",
                    xytext=(0, 5), ha="center", fontsize=8, fontweight="bold",
                    annotation_clip=False)
    fig.tight_layout()
    name = f"{arch}_{mode}_latency.png"
    fig.savefig(Path(out_dir) / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] {name}")


def _ordine_architetture(runs):
    """Sort the architectures by increasing mean throughput."""
    tput = {}
    for r in runs:
        tput.setdefault(r["_arch"], []).append(r.get("throughput_flows_per_sec", 0))
    return sorted(tput, key=lambda a: statistics.mean(tput[a]))


def _griglia_barre_arch(configs, archs, valore):
    """Prepare positions, labels, colours, values and centres for the multi-architecture comparisons."""
    pos, etich, colori, vals, centri = [], [], [], [], []
    x = 0.0
    for c in configs:
        inizio = x
        for ai, a in enumerate(archs):
            v = valore(c, a)
            if v is None:
                continue
            pos.append(x)
            etich.append(a)
            colori.append(_colore_arch(ai))
            vals.append(v)
            x += 1.0
        centri.append((inizio + x - 1.0) / 2)
        x += 0.9
    return pos, etich, colori, vals, centri


def _rifinisci_assi_arch(ax, pos, etich, configs, centri, ylabel, vals):
    """Set axes and labels for the multi-architecture comparison."""
    ax.set_xticks(pos); ax.set_xticklabels(etich, fontsize=10, rotation=25, ha="right")
    ax.set_xlim(pos[0] - 0.85, pos[-1] + 0.85)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(vals) * 1.16)
    ax.grid(axis="y", alpha=0.3)
    if len(configs) > 1:
        for centro, (ds, m) in zip(centri, configs):
            ax.annotate(f"{ds} · Mod {m}", (centro, -0.20), xycoords=("data", "axes fraction"),
                        ha="center", va="top", fontsize=9, fontweight="bold")


def plot_multiarch_throughput(runs, out_dir):
    """Compare throughput across architectures, sorted by performance."""
    archs = _ordine_architetture(runs)
    if len(archs) < 2:
        return
    if len(archs) > len(ARCH_COLORS):
        print(f"  AVVISO: {len(archs)} architetture ma {len(ARCH_COLORS)} colori: si ripetono "
              f"(l'identita' resta nelle etichette sotto le barre).")
    agg = {}
    for r in runs:
        key = (r.get("dataset", "?"), r.get("mode", "?"))
        a = agg.setdefault(key, {}).setdefault(r["_arch"], {"tput": [], "gbps": []})
        a["tput"].append(r.get("throughput_flows_per_sec", 0))
        a["gbps"].append(r.get("throughput_gbps", 0))
    configs = sorted(agg)
    media = lambda c, a, k: statistics.mean(agg[c][a][k]) if agg[c].get(a) else None
    pos, etich, colori, tput, centri = _griglia_barre_arch(configs, archs,
                                                           lambda c, a: media(c, a, "tput"))
    if not pos:
        return
    gbps = []
    for c in configs:
        for a in archs:
            v = media(c, a, "gbps")
            if v is not None:
                gbps.append(v)
    fig, ax = plt.subplots(figsize=(max(7.0, 1.15 * len(pos) + 3.5), 5.2))
    bars = ax.bar(pos, tput, width=0.62, color=colori)
    _rifinisci_barre(bars)
    _rifinisci_assi_arch(ax, pos, etich, configs, centri, "throughput (flussi/s)", tput)
    for b, v, g in zip(bars, tput, gbps):
        ax.annotate(f"{v:,.0f} fl/s  ·  {g:.2f} Gbit/s", (b.get_x() + b.get_width() / 2, v),
                    textcoords="offset points", xytext=(0, 4), ha="center", va="bottom",
                    fontsize=9, fontweight="bold")
    _asse_gemello_gbps(ax, list(zip(tput, gbps)))
    coda = "" if len(configs) > 1 else f" — {configs[0][0]} · Mod {configs[0][1]}"
    ax.set_title(f"Confronto throughput fra architetture{coda}")
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "multiarch_comparison_throughput.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("  [plot] multiarch_comparison_throughput.png")


def plot_multiarch_memory(runs, out_dir):
    """Compare the peak memory across architectures."""
    archs = _ordine_architetture(runs)
    if len(archs) < 2:
        return
    agg = {}
    for r in runs:
        key = (r.get("dataset", "?"), r.get("mode", "?"))
        agg.setdefault(key, {}).setdefault(r["_arch"], []).append(r.get("peak_rss_mb", 0))
    configs = sorted(agg)
    pos, etich, colori, rss, centri = _griglia_barre_arch(
        configs, archs, lambda c, a: statistics.mean(agg[c][a]) if agg[c].get(a) else None)
    if not pos or not any(v > 0 for v in rss):
        return
    fig, ax = plt.subplots(figsize=(max(7.0, 1.15 * len(pos) + 3.5), 5.2))
    bars = ax.bar(pos, rss, width=0.62, color=colori)
    _rifinisci_barre(bars)
    _rifinisci_assi_arch(ax, pos, etich, configs, centri, "picco RSS (MB)", rss)
    for b, v in zip(bars, rss):
        if v > 0:
            ax.annotate(f"{v:,.0f} MB", (b.get_x() + b.get_width() / 2, v),
                        textcoords="offset points", xytext=(0, 4), ha="center", va="bottom",
                        fontsize=9, fontweight="bold")
    coda = "" if len(configs) > 1 else f" — {configs[0][0]} · Mod {configs[0][1]}"
    ax.set_title(f"Confronto memoria (RSS) fra architetture{coda}")
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "multiarch_comparison_memory.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("  [plot] multiarch_comparison_memory.png")


def plot_multiarch_latency(runs, out_dir):
    """Compare the total latency per flow across architectures."""
    archs = _ordine_architetture(runs)
    dati = {a: [] for a in archs}
    for r in runs:
        dati[r["_arch"]].extend(r.get("latency_us", {}).get("total", {}).get("samples_us", []))
    archs = [a for a in archs if dati[a]]
    if len(archs) < 2:
        return
    data = [dati[a] for a in archs]
    medie = [statistics.median(s) for s in data]
    fig, ax = plt.subplots(figsize=(max(7.0, 1.9 * len(archs) + 2.5), 5.2))
    bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.6,
                    medianprops={"color": "black", "linewidth": 1.5})
    for ai, patch in enumerate(bp["boxes"]):
        c = matplotlib.colors.to_rgb(_colore_arch(ai))
        patch.set_facecolor(c); patch.set_edgecolor(tuple(x * 0.72 for x in c))
        patch.set_linewidth(1.0); patch.set_alpha(1.0)
    log = min(medie) > 0 and max(medie) / min(medie) > 5
    if log:
        ax.set_yscale("log")
    ax.set_xticks(range(1, len(archs) + 1))
    ax.set_xticklabels(archs, rotation=25, ha="right", fontsize=10)
    ax.set_ylabel("Latenza totale (us / flusso)" + (" — scala log" if log else ""))
    ax.grid(axis="y", alpha=0.3, which="both" if log else "major")
    for i, (samp, med) in enumerate(zip(data, medie), start=1):
        ax.annotate(f"{med:.1f} us", (i, _whisker_top(samp)), textcoords="offset points",
                    xytext=(0, 5), ha="center", fontsize=8, fontweight="bold", annotation_clip=False)
    if not log:
        ax.set_ylim(0, max(_whisker_top(s) for s in data) * 1.18)
    ax.set_title("Confronto latenza totale per flusso fra architetture")
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "multiarch_comparison_latency.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("  [plot] multiarch_comparison_latency.png")


def main():
    p = argparse.ArgumentParser(description="Visualizza i benchmark JSON di infer.py --bench (WP-10).")
    p.add_argument("--bench-dir", default=str(Path(__file__).resolve().parent / "benchmarks"))
    p.add_argument("--arch", default=None, help="filtra una sola architettura")
    p.add_argument("--output", default=str(Path(__file__).resolve().parent / "plots"))
    args = p.parse_args()
    runs = load_runs(args.bench_dir, args.arch)
    if not runs:
        raise SystemExit(f"nessun benchmark JSON in {args.bench_dir} (il --bench dettagliato e' WP-10)")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_arch = {}
    for r in runs:
        by_arch.setdefault(r["_arch"], []).append(r)
    for arch, arch_runs in sorted(by_arch.items()):
        plot_throughput_bars(arch, arch_runs, out_dir)
        plot_memory_bars(arch, arch_runs, out_dir)
        by_cfg = {}
        for r in arch_runs:
            by_cfg.setdefault((r.get("dataset", "?"), r.get("mode", "?")), []).append(r)
        for (ds, mode), rs in sorted(by_cfg.items()):
            plot_latency_boxplot(arch, mode, ds, _merge_latency(rs), out_dir)
    plot_multiarch_throughput(runs, out_dir)
    plot_multiarch_memory(runs, out_dir)
    plot_multiarch_latency(runs, out_dir)


if __name__ == "__main__":
    main()
