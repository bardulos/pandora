#!/usr/bin/env python3
# TAG: ONE-SHOT | 2026-07-13 | chiusura par.7 ES-transfer PA (versione riparata) | vedi docs/refactoring_censimento.md
"""Chiusura §7 — trasferimento del criterio d'arresto label-free sul vincitore PA #589 (offline, RIPARATO).

Sola lettura sui 19 seed_*.json (runs/secondo_stadio/es_transfer_pa/, da tools/pa_es_history.py). Nessun
training; #589 NON viene ri-selezionato: si caratterizza il METODO d'arresto.

REPARAZIONE del verdetto (il precedente era confondato da un riferimento e_lab mal-specificato: la
realistic_es patience-15 sulla curva AUC-PR-reali SEGHETTATA aggancia un plateau precoce, mediana ep16 vs
argmax vero ep63, e leggeva un valore fortunato della metrica vera). Ora:

  A1  TETTO RAGGIUNGIBILE (non uno stopper): e_ceiling = argmax della metrica VERA (curva 4 MCC_bal@pi;
      in parallelo curva 5 MCC@FPR1%). È la migliore epoca selezionabile con label perfette. Il costo
      label-free è Delta = metrica_vera(e_deploy) - metrica_vera(e_ceiling), <= 0 per costruzione.
  A2  DEPLOY = realistic_es patience-15 + restore-best-in-finestra sul MIGLIOR monitor label-free loggato:
      curva 3 (MCC_bal-vs-pseudo a soglia benigna FISSA). La curva 2 (AUC-PR-vs-pseudo) satura ed è ESCLUSA.
  A3  PIATTEZZA DEL PLATEAU (falsificabile): inizio_plateau = prima epoca oltre cui la metrica vera SMUSSATA
      resta entro BAND dal suo max (settling); sigma_plateau = rumore intra-traiettoria su [inizio_plateau:].
      Conteggi: (i) e_deploy dentro il plateau; (ii) |Delta| <= sigma_plateau.
  A4  DOPPIO VERDETTO: pre-registrato (|media Delta| vs sigma_inter ~0,008, com'è, con nota) + robusto
      (mediana/IQR di Delta sui 19 semi, OUTLIER inclusi e nominati, mai scartati). #589 sopravvive sse il
      plateau è piatto E la mediana di Delta è piccola includendo gli estremi.

Output: es_transfer_pa_v2.csv · tabella a schermo (doppio verdetto + conteggi A3) · es_transfer_pa_v2.png
(metrica vera + plateau + e_ceiling + e_deploy, mirror figura DAE) · es_transfer_pa_v2_loss.png (loss di
classificazione: satura → limite noto A5).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np

# curva 3 = miglior monitor label-free (deploy); curve 4/5 = metriche vere (tetto + lettura). Le curve 1
# (AUC-PR-reali, ex-riferimento lab CONFONDATO) e 2 (AUC-PR-pseudo, satura, ESCLUSA) non entrano nel test riparato.
C3 = "history_3_mccbal_pseudo_fixedp99"
C4, C5 = "history_4_mccbal_true", "history_5_mccfpr1_true"
L_MPSEUDO, L_MREAL = "loss_monitor_pseudo", "loss_monitor_real"

SIGMA_REF = 0.008    # sigma inter-seme di MCC_bal per #569/#589 (dalla compressione) — yardstick pre-registrato
PATIENCE = 15        # patience dell'arresto realistico (MLP_PATIENCE)
BAND = 0.02          # banda DICHIARATA (unità MCC_bal, su curva smussata) per l'appartenenza al plateau
SMOOTH_W = 5         # finestra della media mobile centrata (separa trend da rumore)
RISE_END = 20        # fine della salita (dichiarata): il LIVELLO del plateau = mediana della metrica vera su [RISE_END:]


def realistic_es(monitor: list[float], mode: str, patience: int) -> int:
    """Restore-best-in-finestra: epoca del miglior valore FINO all'arresto (patience epoche senza migliorare)."""
    best = -np.inf if mode == "max" else np.inf
    best_ep, cnt = 0, 0
    for i, v in enumerate(monitor):
        v = float(v)
        improved = (v > best) if mode == "max" else (v < best)
        if improved:
            best, best_ep, cnt = v, i, 0
        else:
            cnt += 1
            if cnt >= patience:
                return best_ep
    return best_ep


def smooth(v: np.ndarray, w: int = SMOOTH_W) -> np.ndarray:
    """Media mobile centrata con finestra ristretta ai bordi (nessun artefatto di padding)."""
    v = np.asarray(v, float); n = len(v); out = np.empty(n); half = w // 2
    for i in range(n):
        out[i] = v[max(0, i - half):min(n, i + half + 1)].mean()
    return out


def plateau(v: np.ndarray, band: float = BAND) -> tuple[int, float, bool]:
    """Inizio del plateau (settling) sulla curva SMUSSATA + rumore intra-plateau sulla curva GREZZA.

    inizio_plateau = prima epoca e oltre cui la smussata resta entro `band` dal suo max (per TUTTE le epoche
    successive → falsificabile: un degrado tardivo spinge l'inizio in avanti o lo annulla). Ritorna anche se
    un plateau non-degenere è stato trovato (found = inizio < ultime `PATIENCE` epoche).
    """
    sm = smooth(v); M = sm.max(); ok = sm >= (M - band); n = len(v); start = n - 1
    for e in range(n):
        if ok[e:].all():
            start = e; break
    sig = float(np.std(v[start:])) if start < n - 1 else float(np.std(v[-max(2, n // 4):]))
    return start, sig, bool(start < n - PATIENCE)


def analyze(history_dir: Path) -> list[dict]:
    files = sorted(glob.glob(str(history_dir / "seed_*.json")),
                   key=lambda f: int(f.split("seed_")[1].split(".")[0]))
    if not files:
        raise SystemExit(f"nessun seed_*.json in {history_dir}")
    rows = []
    for f in files:
        d = json.load(open(f))
        c3, c4, c5 = (np.asarray(d[k], float) for k in (C3, C4, C5))
        n = int(d["n_epochs"])
        e_ceil4, e_ceil5 = int(np.argmax(c4)), int(np.argmax(c5))
        e_deploy = realistic_es(c3, "max", PATIENCE)                    # A2: miglior monitor label-free
        d4 = float(c4[e_deploy] - c4[e_ceil4])                          # A1: costo vs tetto argmax (<=0)
        d5 = float(c5[e_deploy] - c5[e_ceil5])
        level = float(np.median(c4[RISE_END:]))                         # LIVELLO robusto del plateau (post-rise)
        d4_lvl = float(c4[e_deploy] - level)                            # costo vs LIVELLO (scompone il bias argmax)
        ceil_bias = float(c4[e_ceil4] - level)                          # bias del picco-di-rumore (tetto sopra il livello)
        pstart, sigp, found = plateau(c4)                              # A3
        rows.append(dict(
            seed=int(d["seed"]), n=n,
            e_ceiling_mccbal=e_ceil4, e_ceiling_mccfpr=e_ceil5, e_deploy=e_deploy,
            mccbal_ceiling=round(float(c4[e_ceil4]), 5), mccbal_deploy=round(float(c4[e_deploy]), 5),
            mccbal_level=round(level, 5), mccfpr_ceiling=round(float(c5[e_ceil5]), 5),
            mccfpr_deploy=round(float(c5[e_deploy]), 5),
            delta_mccbal=round(d4, 5), delta_mccbal_vs_level=round(d4_lvl, 5),
            ceiling_bias=round(ceil_bias, 5), delta_mccfpr=round(d5, 5),
            plateau_start=pstart, sigma_plateau=round(sigp, 5), plateau_found=int(found),
            in_plateau=int(e_deploy >= pstart), within_noise=int(abs(d4) <= sigp),
            below_level=int(d4_lvl < -0.005)))
    return rows


def write_csv(rows: list[dict], out_csv: Path) -> None:
    with open(out_csv, "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def summarize(rows: list[dict]) -> None:
    ns = len(rows)
    d4 = np.array([r["delta_mccbal"] for r in rows])
    d5 = np.array([r["delta_mccfpr"] for r in rows])
    sigp = np.array([r["sigma_plateau"] for r in rows])
    pstart = np.array([r["plateau_start"] for r in rows])
    edep = np.array([r["e_deploy"] for r in rows])
    in_pl = sum(r["in_plateau"] for r in rows)
    within = sum(r["within_noise"] for r in rows)
    found = sum(r["plateau_found"] for r in rows)
    ceil_lvl = np.array([r["mccbal_ceiling"] for r in rows])

    print("=" * 98)
    print(f"CHIUSURA §7 — ES-transfer PA #589 RIPARATO · {ns} semi · patience {PATIENCE} · BAND {BAND} · "
          f"smooth {SMOOTH_W}")
    print("=" * 98)
    print(f"  tetto = argmax metrica vera (label perfette) · deploy = realistic_es su curva 3 "
          f"(MCC_bal-vs-pseudo, soglia benigna fissa); curva 2 ESCLUSA (satura)")
    print(f"  sigma_inter pre-registrato (compressione) = {SIGMA_REF} · "
          f"sigma_inter osservato del tetto = {ceil_lvl.std():.4f}")

    print(f"\n  A3 — PIATTEZZA DEL PLATEAU (metrica vera MCC_bal@pi)")
    print(f"     plateau trovato (non degenere): {found}/{ns} · inizio_plateau med ep{int(np.median(pstart))} "
          f"(min {pstart.min()}, max {pstart.max()})")
    print(f"     sigma_plateau (rumore intra-traiettoria): med {np.median(sigp):.4f} · max {sigp.max():.4f}")
    print(f"     (i)  e_deploy DENTRO il plateau (e_deploy>=inizio): {in_pl}/{ns}  "
          f"(e_deploy med ep{int(np.median(edep))})")
    print(f"     (ii) |Delta_MCC_bal| <= sigma_plateau: {within}/{ns}")

    print(f"\n  A4 — DOPPIO VERDETTO su Delta_MCC_bal = MCC_bal_vero(e_deploy) - MCC_bal_vero(tetto)  [<=0]")
    print(f"     PRE-REGISTRATO (media vs sigma_inter): media {d4.mean():+.4f} · |media| {abs(d4.mean()):.4f} "
          f"vs {SIGMA_REF} → {'ENTRO' if abs(d4.mean()) <= SIGMA_REF else 'OLTRE'} "
          f"(NB: la media non anticipava la struttura plateau+rumore; è trascinata dalla coda)")
    q1, med, q3 = np.percentile(d4, [25, 50, 75])
    print(f"     ROBUSTO (mediana/IQR, OUTLIER INCLUSI): mediana {med:+.4f} · IQR [{q1:+.4f}, {q3:+.4f}] · "
          f"min {d4.min():+.4f} · max {d4.max():+.4f}")
    worst = sorted(rows, key=lambda r: r["delta_mccbal"])[:3]
    print(f"     estremi (NON scartati): " +
          " · ".join(f"seme {r['seed']} Delta {r['delta_mccbal']:+.4f} (e_deploy ep{r['e_deploy']})"
                     for r in worst))
    print(f"     |mediana| {abs(med):.4f} vs sigma_inter {SIGMA_REF} → "
          f"{'ENTRO' if abs(med) <= SIGMA_REF else 'OLTRE'} · vs sigma_plateau med {np.median(sigp):.4f} → "
          f"{'ENTRO' if abs(med) <= np.median(sigp) else 'OLTRE'}")

    print(f"\n  A4 — parallelo su MCC@FPR1%: mediana {np.median(d5):+.4f} · "
          f"IQR [{np.percentile(d5,25):+.4f}, {np.percentile(d5,75):+.4f}] · min {d5.min():+.4f}")

    # --- SCOMPOSIZIONE: il tetto=argmax è un PICCO DI RUMORE sopra il livello del plateau ---
    d4lvl = np.array([r["delta_mccbal_vs_level"] for r in rows])
    bias = np.array([r["ceiling_bias"] for r in rows])
    below = sum(r["below_level"] for r in rows)
    print(f"\n  SCOMPOSIZIONE — Delta vs tetto(argmax) = [deploy − LIVELLO] − [bias picco-di-rumore]")
    print(f"     deploy − LIVELLO(mediana post-rise ep{RISE_END}): mediana {np.median(d4lvl):+.4f} · "
          f"IQR [{np.percentile(d4lvl,25):+.4f}, {np.percentile(d4lvl,75):+.4f}] · min {d4lvl.min():+.4f}")
    print(f"     tetto(argmax) − LIVELLO (bias picco-di-rumore): mediana {np.median(bias):+.4f}")
    print(f"     → la mediana Delta-vs-tetto ({med:+.4f}) è QUASI TUTTA bias dell'argmax; il deploy consegna il LIVELLO")
    worst3 = sorted(rows, key=lambda r: r["delta_mccbal_vs_level"])[:3]
    worst3_s = ", ".join(f"{r['seed']}={r['delta_mccbal_vs_level']:+.3f}" for r in worst3)
    print(f"     MA CODA REALE: deploy SOTTO il livello (<-0,005) in {below}/{ns} semi (3 peggiori: {worst3_s})")

    # --- VERDETTO: due letture (tetto-argmax severo vs livello), la coda decide la robustezza ---
    plateau_flat = (found >= ns - 1) and (in_pl >= ns - 1)     # A3 severo (banda attorno al MAX, sensibile al rumore)
    strict_ok = abs(med) <= SIGMA_REF                          # Delta vs tetto-argmax entro sigma_inter
    level_ok = abs(np.median(d4lvl)) <= np.median(sigp)        # deploy al LIVELLO (mediana) entro il rumore
    print(f"\n  VERDETTO SOPRAVVIVENZA #589 (due letture):")
    print(f"     SEVERO (tetto=argmax, A3 banda-su-max): plateau_piatto={plateau_flat} (in-plateau {in_pl}/{ns}) · "
          f"|mediana Delta| {abs(med):.4f} vs sigma_inter {SIGMA_REF} → {'ENTRO' if strict_ok else 'OLTRE'}")
    print(f"     LIVELLO (tetto=livello plateau): deploy al livello mediana {np.median(d4lvl):+.4f} entro sigma_plateau "
          f"{np.median(sigp):.4f} → {'SÌ' if level_ok else 'NO'}; ma coda {below}/{ns} sotto il livello")
    print(f"     → CONTESO: mediana SICURA (deploy≈livello) ma CODA rischiosa (~{below}/{ns} sotto, fino a "
          f"{d4lvl.min():+.3f}). La sopravvivenza dipende da come si pesa la coda: decisione maintainer.")
    print("=" * 98)


def _pick_seeds(rows: list[dict], prefer: list[int]) -> list[int]:
    """Semi rappresentativi: outlier peggiore (esplicito) + mediano + uno preferito/tipico."""
    by = sorted(rows, key=lambda r: r["delta_mccbal"])
    worst = by[0]["seed"]
    med = sorted(rows, key=lambda r: abs(r["delta_mccbal"]))[len(rows) // 2]["seed"]
    order = [worst, med] + list(prefer)
    return list(dict.fromkeys(order))[:3]


def make_figures(rows: list[dict], history_dir: Path, out_dir: Path, prefer: list[int]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    byd = {r["seed"]: r for r in rows}
    sel = [s for s in _pick_seeds(rows, prefer) if (history_dir / f"seed_{s}.json").exists()]

    # ---- figura-metrica: metrica vera (rumorosa) + LIVELLO±σ + tetto=argmax (picco rumore) + deploy ----
    fig, axes = plt.subplots(1, len(sel), figsize=(6.4 * len(sel), 4.7), squeeze=False)
    for ax, sd in zip(axes[0], sel):
        d = json.load(open(history_dir / f"seed_{sd}.json"))
        c4 = np.asarray(d[C4], float); r = byd[sd]; x = range(len(c4))
        lvl, sig = r["mccbal_level"], r["sigma_plateau"]
        ax.plot(x, c4, color="tab:blue", lw=1.0, alpha=0.8, label="MCC_bal@π vera (per-epoca)")
        ax.plot(x, smooth(c4), color="tab:blue", lw=2.2, alpha=0.5, label="smussata")
        ax.axhspan(lvl - sig, lvl + sig, color="tab:gray", alpha=0.12,
                   label=f"livello plateau ±σ ({lvl:.3f}±{sig:.3f})")
        ax.axhline(lvl, color="tab:gray", ls="-", lw=1.0)
        ax.axvline(r["e_ceiling_mccbal"], color="tab:green", lw=2.0,
                   label=f"tetto = argmax (picco rumore, ep{r['e_ceiling_mccbal']+1})")
        ax.axvline(r["e_deploy"], color="tab:red", ls=":", lw=2.0,
                   label=f"deploy label-free (ep{r['e_deploy']+1}; Δ vs livello {r['delta_mccbal_vs_level']:+.3f})")
        ax.set_title(f"seme {sd} (n={r['n']})", fontsize=11); ax.set_xlabel("epoca")
        ax.set_ylabel("MCC_bal@π vera"); ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("Chiusura §7 — PA #589: metrica vera = plateau RUMOROSO; il tetto=argmax è un picco di rumore "
                 "(verde). Il deploy (rosso) consegna il livello nel tipico, ma cade in avvallamenti nella coda "
                 "(es. 1337)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "es_transfer_pa_v2.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- figura-loss: la BCE di classificazione satura (limite noto A5) ----
    sel_l = [s for s in sel if L_MPSEUDO in json.load(open(history_dir / f"seed_{s}.json"))]
    if not sel_l:
        return
    fig, axes = plt.subplots(1, len(sel_l), figsize=(6.4 * len(sel_l), 4.7), squeeze=False)
    for ax, sd in zip(axes[0], sel_l):
        d = json.load(open(history_dir / f"seed_{sd}.json"))
        lps = np.asarray(d[L_MPSEUDO], float); lre = np.asarray(d[L_MREAL], float); x = range(len(lps))
        ax.plot(x, lps, color="tab:red", lw=1.5, label="BCE ben_mon vs pseudo (satura)")
        ax.plot(x, lre, color="tab:orange", lw=1.2, ls="--", label="BCE ben_mon vs reali")
        ax.set_title(f"seme {sd}", fontsize=11); ax.set_xlabel("epoca"); ax.set_ylabel("loss BCE held-out")
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Limite noto (A5): con pseudo canoniche la BCE di classificazione benigni-vs-sintetici "
                 "satura → serve open-space (pseudo più dure) — materia cap4", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "es_transfer_pa_v2_loss.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--history-dir", default="runs/secondo_stadio/es_transfer_pa")
    ap.add_argument("--out-dir", default="runs/secondo_stadio/es_transfer_pa")
    ap.add_argument("--prefer-seeds", type=int, nargs="+", default=[2039, 42])
    ap.add_argument("--no-fig", action="store_true")
    a = ap.parse_args()

    history_dir, out_dir = Path(a.history_dir), Path(a.out_dir)
    rows = analyze(history_dir)
    write_csv(rows, out_dir / "es_transfer_pa_v2.csv")
    if not a.no_fig:
        make_figures(rows, history_dir, out_dir, a.prefer_seeds)
    summarize(rows)
    print(f"\nes_transfer_pa_v2.csv/.png (+_loss.png) in {out_dir} · {len(rows)} semi")


if __name__ == "__main__":
    main()
