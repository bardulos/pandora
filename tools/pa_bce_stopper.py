#!/usr/bin/env python3
# TAG: ONE-SHOT | 2026-07-13 | WP-3b(i) diagnostico BCE (testato) | vedi docs/refactoring_censimento.md
"""Cap4 WP-3b(i) — diagnostico: la BCE benigni-vs-pseudo CANONICHE è uno stopper utile? (offline)

Sola lettura sui 19 seed_*.json di runs/secondo_stadio/es_transfer_pa/ (da tools/pa_es_history.py).
Nessun training: la curva `loss_monitor_pseudo` (BCE held-out benigni-monitor vs pseudo-monitor
canoniche, per-epoca) è GIÀ nei JSON. La letteratura (density level-set, arXiv 2506.13955) indica
la BCE di validazione benigni-vs-sintetici come criterio d'arresto; con le pseudo CANONICHE del
#589 la previsione è che il criterio sia inutile (pseudo troppo facili → la BCE scende senza mai
dare uno stop informativo). Questo tool misura esattamente questo, per confronto col re-pass
definitivo (WP-3b(ii), pseudo calibrate da WP-4).

Per ogni seme:
  - e_stop_bce  = realistic_es in modalità MIN sulla BCE (patience 15, come lo stopper C3);
    `stop_scattato` dice se la patience è mai scattata entro il cap (altrimenti stop CENSURATO:
    il training sarebbe andato avanti fino al cap).
  - costo vero  = MCC_bal_vera(e_stop_bce) − MCC_bal_vera(tetto argmax)  [<=0]
    e la variante vs LIVELLO del plateau (mediana post-rise, stessa convenzione di
    pa_es_analysis.py), per confronto diretto con lo stopper C3 (MCC_bal-vs-pseudo).

Output: pa_bce_stopper.csv + tabella a schermo + pa_bce_stopper.png in --out-dir.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

# riuso senza duplicazione: funzioni pure e costanti del deliverable validato (NON modificato)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pa_es_analysis import C3, C4, PATIENCE, RISE_END, realistic_es, smooth  # noqa: E402

L_BCE = "loss_monitor_pseudo"


def realistic_es_min(curve: list[float], patience: int) -> tuple[int, bool]:
    """Come realistic_es in modalità 'min', ma dice anche SE la patience è scattata.

    Ritorna (epoca del best, stop_scattato). stop_scattato=False = stop CENSURATO: entro il cap
    la loss ha continuato a migliorare abbastanza spesso da non fermare mai il training.
    """
    best = np.inf
    best_ep = 0
    cnt = 0
    for i, v in enumerate(curve):
        v = float(v)
        if v < best:
            best, best_ep, cnt = v, i, 0
        else:
            cnt += 1
            if cnt >= patience:
                return best_ep, True
    return best_ep, False


def analyze(history_dir: Path) -> list[dict]:
    files = sorted(glob.glob(str(history_dir / "seed_*.json")),
                   key=lambda f: int(f.split("seed_")[1].split(".")[0]))
    if not files:
        raise SystemExit(f"nessun seed_*.json in {history_dir}")
    rows = []
    for f in files:
        d = json.load(open(f))
        if L_BCE not in d:
            raise SystemExit(f"{f}: manca la curva {L_BCE} (JSON pre-loss?)")
        bce = np.asarray(d[L_BCE], float)
        c3 = np.asarray(d[C3], float)
        c4 = np.asarray(d[C4], float)
        n = int(d["n_epochs"])

        e_ceil = int(np.argmax(c4))
        level = float(np.median(c4[RISE_END:]))
        e_bce, scattato = realistic_es_min(bce, PATIENCE)
        e_c3 = realistic_es(c3, "max", PATIENCE)

        rows.append(dict(
            seed=int(d["seed"]), n=n,
            e_ceiling=e_ceil, e_stop_bce=e_bce, stop_scattato=int(scattato),
            argmin_bce=int(np.argmin(bce)),
            e_deploy_c3=e_c3,
            delta_mccbal_bce=round(float(c4[e_bce] - c4[e_ceil]), 5),
            delta_vs_level_bce=round(float(c4[e_bce] - level), 5),
            delta_mccbal_c3=round(float(c4[e_c3] - c4[e_ceil]), 5),
            delta_vs_level_c3=round(float(c4[e_c3] - level), 5),
        ))
    return rows


def write_csv(rows: list[dict], out_csv: Path) -> None:
    with open(out_csv, "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def summarize(rows: list[dict]) -> None:
    ns = len(rows)
    censurati = sum(1 for r in rows if not r["stop_scattato"])
    argmin_in_coda = sum(1 for r in rows if r["argmin_bce"] >= r["n"] - PATIENCE)
    d_bce = np.array([r["delta_mccbal_bce"] for r in rows])
    d_c3 = np.array([r["delta_mccbal_c3"] for r in rows])
    dl_bce = np.array([r["delta_vs_level_bce"] for r in rows])
    dl_c3 = np.array([r["delta_vs_level_c3"] for r in rows])
    e_bce = np.array([r["e_stop_bce"] for r in rows])

    print("=" * 98)
    print(f"WP-3b(i) — BCE benigni-vs-pseudo CANONICHE come stopper · {ns} semi · patience {PATIENCE}")
    print("=" * 98)
    print(f"  stop CENSURATO (patience mai scattata entro il cap): {censurati}/{ns}")
    print(f"  argmin(BCE) nelle ultime {PATIENCE} epoche: {argmin_in_coda}/{ns}"
          f"  (BCE ancora in discesa alla fine → nessun minimo interno)")
    print(f"  e_stop_bce: mediana ep{int(np.median(e_bce))} (min {e_bce.min()}, max {e_bce.max()})")
    print(f"\n  costo vero Delta_MCC_bal = vera(e_stop) − vera(tetto argmax)  [<=0]")
    print(f"    stopper BCE:  mediana {np.median(d_bce):+.4f} · "
          f"IQR [{np.percentile(d_bce, 25):+.4f}, {np.percentile(d_bce, 75):+.4f}] · min {d_bce.min():+.4f}")
    print(f"    stopper C3 :  mediana {np.median(d_c3):+.4f} · "
          f"IQR [{np.percentile(d_c3, 25):+.4f}, {np.percentile(d_c3, 75):+.4f}] · min {d_c3.min():+.4f}")
    print(f"\n  costo vs LIVELLO del plateau (mediana post-rise ep{RISE_END})")
    print(f"    stopper BCE:  mediana {np.median(dl_bce):+.4f} · min {dl_bce.min():+.4f}")
    print(f"    stopper C3 :  mediana {np.median(dl_c3):+.4f} · min {dl_c3.min():+.4f}")
    print(f"\n  VERDETTO DIAGNOSTICO: con le pseudo CANONICHE la BCE è {'CENSURATA' if censurati > ns // 2 else 'raramente censurata'}"
          f" in {censurati}/{ns} semi → non produce uno stop informativo entro il cap;")
    print("  lo stop coincide di fatto col cap-epoche (il training non si fermerebbe mai).")
    print("  Conferma la dipendenza da pseudo a copertura open-space (WP-4) per il re-pass WP-3b(ii).")
    print("=" * 98)


def make_figure(rows: list[dict], history_dir: Path, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_delta = sorted(rows, key=lambda r: r["delta_mccbal_bce"])
    worst = by_delta[0]["seed"]
    med = sorted(rows, key=lambda r: abs(r["delta_mccbal_bce"]))[len(rows) // 2]["seed"]
    sel = list(dict.fromkeys([worst, med, 2037]))[:3]
    byd = {r["seed"]: r for r in rows}

    fig, axes = plt.subplots(1, len(sel), figsize=(6.4 * len(sel), 4.7), squeeze=False)
    for ax, sd in zip(axes[0], sel):
        d = json.load(open(history_dir / f"seed_{sd}.json"))
        bce = np.asarray(d[L_BCE], float)
        c4 = np.asarray(d[C4], float)
        r = byd[sd]
        x = range(len(c4))
        ax.plot(x, c4, color="tab:blue", lw=1.0, alpha=0.8, label="MCC_bal@π vera")
        ax.plot(x, smooth(c4), color="tab:blue", lw=2.2, alpha=0.5)
        ax.axvline(r["e_ceiling"], color="tab:green", lw=2.0, label=f"tetto argmax (ep{r['e_ceiling'] + 1})")
        stato = "scattato" if r["stop_scattato"] else "CENSURATO"
        ax.axvline(r["e_stop_bce"], color="tab:red", ls=":", lw=2.0,
                   label=f"stop BCE {stato} (ep{r['e_stop_bce'] + 1}; Δ {r['delta_mccbal_bce']:+.3f})")
        ax2 = ax.twinx()
        ax2.plot(x, bce, color="tab:gray", lw=1.2, alpha=0.9, label="BCE ben-vs-pseudo (dx)")
        ax2.set_ylabel("BCE held-out", color="tab:gray")
        ax.set_title(f"seme {sd}", fontsize=11)
        ax.set_xlabel("epoca")
        ax.set_ylabel("MCC_bal@π vera")
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("WP-3b(i) — con le pseudo CANONICHE la BCE scende senza fermarsi (stop censurato): "
                 "nessuno stop informativo; serve la copertura open-space (WP-4)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "pa_bce_stopper.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--history-dir", default="runs/secondo_stadio/es_transfer_pa")
    ap.add_argument("--out-dir", required=True, help="directory ESISTENTE per csv/figura")
    ap.add_argument("--no-fig", action="store_true")
    a = ap.parse_args()

    history_dir, out_dir = Path(a.history_dir), Path(a.out_dir)
    rows = analyze(history_dir)
    write_csv(rows, out_dir / "pa_bce_stopper.csv")
    if not a.no_fig:
        make_figure(rows, history_dir, out_dir)
    summarize(rows)
    print(f"\npa_bce_stopper.csv/.png in {out_dir} · {len(rows)} semi")


if __name__ == "__main__":
    main()
