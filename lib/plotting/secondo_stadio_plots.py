"""lib/plotting/secondo_stadio_plots.py — figure del pilastro secondo_stadio (cap3).

Piano 2D dello score (log10 s_DAE x logit_PA) con pseudo-anomalie, frontiera della fusione
(sweep leak-free), prova di calibrazione val->test, frontiera dell'ablazione a 4 regole,
recupero DR per classe (AND vs fusione) e curva prevalenza-positiva MCC_bal(pi).

INVARIANTE plotting-rimovibile: nessun modulo di calcolo importa questo file a livello di
modulo; i driver lo importano con guard try/except al call-site. Stile da base.py
(METHOD_COLORS ha gia' DAE/PA/AND/fused). Port da repo_v5 nuovo_corso_plots.py:86-267 +
secondo_stadio_plots.py:97-149, de-hardcodate le annotazioni della run legacy;
plot_mcc_bal_vs_pi e' NUOVA (fase P7).
"""
import json
from pathlib import Path

import numpy as np

from lib.plotting.base import METHOD_COLORS, savefig_close


def _sweep_leakfree(s: dict, fpr_targets):
    """Per ogni fpr_target calibra theta_union sui SELECT (build_fusion), misura su TEST
    -> (fpr_test, recall_test). Riusa lib.secondo_stadio.fusione (offline)."""
    from lib.secondo_stadio import fusione as F
    fprs, recs = [], []
    for ft in fpr_targets:
        p = F.build_fusion(s["sdae_tr"], s["lg_tr"], s["sdae_sel"], s["lg_sel"],
                           float(s["tau_dae"]), ft, float(s["alpha_and"]))
        fprs.append(F.fpr_of(F.apply_fusion(p, s["sdae_bt"], s["lg_bt"])))
        recs.append(F.recall_of(F.apply_fusion(p, s["sdae_at"], s["lg_at"])))
    return fprs, recs


def plot_fusion_frontier(scores: dict, presets: dict, out_path: Path) -> bool:
    """Frontiera recall-FPR della fusione AND u {logit>theta}: sweep LEAK-FREE di
    theta_union (calibrato su select, valutato su test), punti operativi marcati; verifica
    che i preset cadano sulla curva. La griglia scende sotto alpha_AND cosi' la curva
    include il pavimento solo-AND (theta_union=+inf) e l'eventuale plateau."""
    import matplotlib.pyplot as plt
    fpr_targets = sorted(set([0.001, 0.003] + list(np.geomspace(0.005, 0.05, 28))))
    fprs, recs = _sweep_leakfree(scores, fpr_targets)
    floor_f, floor_r = _sweep_leakfree(scores, [1e-4])   # theta_union=+inf -> solo-AND
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.plot(fprs, recs, "-", color=METHOD_COLORS["fused"], lw=2,
            label="AND u {logit>theta} (sweep leak-free)")
    pr_colors = {"andonly": METHOD_COLORS["AND"], "rec": METHOD_COLORS["fused"],
                 "high": "#9467bd"}
    on_curve = True
    for name, pp in presets.items():
        fx, ry = pp["fused_fpr_test"], pp["fused_recall_test"]
        ax.scatter([fx], [ry], s=110, color=pr_colors.get(name, "k"), zorder=4,
                   edgecolor="white")
        ax.annotate(f"{name}\n({fx:.3f}, {ry:.3f})", (fx, ry),
                    textcoords="offset points", xytext=(8, -4), fontsize=9)
        if pp["fpr_target_val"] is not None:
            pf, pr = _sweep_leakfree(scores, [pp["fpr_target_val"]])
            if abs(pf[0] - fx) > 1e-9 or abs(pr[0] - ry) > 1e-9:
                on_curve = False
        else:
            if abs(floor_f[0] - fx) > 1e-9 or abs(floor_r[0] - ry) > 1e-9:
                on_curve = False
    ax.set_xlabel("FPR (test benigni)")
    ax.set_ylabel("Recall (test attacchi)")
    ax.set_title("Frontiera fusione AND u {logit>theta} (sweep theta_union leak-free)\n"
                 + ("punti operativi sulla curva: OK" if on_curve
                    else "ATTENZIONE: punti NON sulla curva"))
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    savefig_close(fig, out_path, dpi=150)
    return on_curve


def plot_calibration_leakfree(scores: dict, presets: dict, out_path: Path) -> None:
    """Prova del leak-free: FPR-target (calibrato su select) vs FPR realizzato su TEST.
    Punti sulla diagonale = la calibrazione generalizza; lo scostamento sistematico
    quantifica lo shift di distribuzione val->test (da leggere in didascalia)."""
    import matplotlib.pyplot as plt
    targets = list(np.geomspace(0.006, 0.05, 20))
    realized, _ = _sweep_leakfree(scores, targets)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    lo, hi = min(targets) * 0.8, max(targets) * 1.15
    ax.plot([lo, hi], [lo, hi], "--", color="grey", lw=1,
            label="diagonale (target = realizzato)")
    ax.plot(targets, realized, "o-", color="#2ca02c", lw=1.5, ms=4,
            label="FPR realizzato su test")
    cal_colors = {"rec": METHOD_COLORS["fused"], "high": "#9467bd"}
    for name, pp in presets.items():
        if pp["fpr_target_val"] is not None:
            ax.scatter([pp["fpr_target_val"]], [pp["fused_fpr_test"]], s=110, zorder=4,
                       color=cal_colors.get(name, "k"),
                       edgecolor="white", label=f"preset {name}")
    ax.set_xlabel("FPR target (calibrato su benigni-select, val)")
    ax.set_ylabel("FPR realizzato (test benigni held-out)")
    ax.set_title("Calibrazione leak-free: FPR val-target vs realizzato su test\n"
                 "(theta_union calibrata su val, MAI sul test)", fontsize=10)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    savefig_close(fig, out_path, dpi=150)


def plot_score_plane(scores: dict, presets: dict, out_path: Path, n_sample: int = 4000,
                     pseudo: dict = None, typed: bool = False,
                     dominio: str = "CSE") -> None:
    """Piano 2D dello score (log10 s_dae x logit_PA): nuvola benigna + attacchi + zone di
    alert R_AND u {logit>theta_union} (preset rec). Con `pseudo` sovrappone le
    pseudo-anomalie (typed=True: swap=giallo, radial=viola) con limiti robusti a percentili
    (la coda swap a s_dae~0 schiaccerebbe l'asse)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from lib.secondo_stadio import fusione as F
    rng = np.random.default_rng(0)

    def sub(a, b):
        idx = rng.choice(len(a), min(n_sample, len(a)), replace=False)
        return np.asarray(a)[idx], np.asarray(b)[idx]

    sb, lb = sub(scores["sdae_bt"], scores["lg_bt"])
    sa, la = sub(scores["sdae_at"], scores["lg_at"])
    xb = np.log10(np.clip(sb, 1e-12, None))
    xa = np.log10(np.clip(sa, 1e-12, None))
    ir, xp, lp = None, None, None
    if pseudo is not None:
        pn = len(pseudo["sdae_ps"])
        pidx = rng.choice(pn, min(n_sample, pn), replace=False)
        sp = np.asarray(pseudo["sdae_ps"])[pidx]
        lp = np.asarray(pseudo["logit_ps"])[pidx]
        xp = np.log10(np.clip(sp, 1e-300, None))
        if typed and "is_radial" in pseudo:
            ir = np.asarray(pseudo["is_radial"])[pidx].astype(bool)

    p = F.build_fusion(scores["sdae_tr"], scores["lg_tr"], scores["sdae_sel"],
                       scores["lg_sel"], float(scores["tau_dae"]), 0.01,
                       float(scores["alpha_and"]))
    mu, sd = p["mu"], p["sd"]
    tau_x = mu[0] + p["tau_z"] * sd[0]
    theta_and = mu[1] + p["theta_z"] * sd[1]
    theta_uni = (mu[1] + p["theta_union"] * sd[1]
                 if np.isfinite(p["theta_union"]) else None)

    fig, ax = plt.subplots(figsize=(9, 7))
    if pseudo is None:
        allx = np.concatenate([xb, xa])
        ally = np.concatenate([lb, la])
        x0, x1 = allx.min(), allx.max()
        y0, y1 = ally.min(), ally.max()
    else:
        allx = np.concatenate([xb, xa, xp])
        ally = np.concatenate([lb, la, lp])
        x0, x1 = np.percentile(allx, 1.0), allx.max()
        y0, y1 = ally.min(), np.percentile(ally, 99.5)
    xpad = 0.03 * (x1 - x0)
    ypad = 0.05 * (y1 - y0)
    x0, x1, y0, y1 = x0 - xpad, x1 + xpad, y0 - ypad, y1 + ypad
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)

    ALERT = METHOD_COLORS["fused"]
    top_and = theta_uni if (theta_uni is not None and theta_uni > theta_and) else y1
    ax.fill_between([tau_x, x1], theta_and, top_and, color=ALERT, alpha=0.11, lw=0, zorder=0)
    if theta_uni is not None:
        ax.fill_between([x0, x1], theta_uni, y1, color=ALERT, alpha=0.11, lw=0, zorder=0)

    ax.scatter(xb, lb, s=6, alpha=0.25, color=METHOD_COLORS["benign"],
               label="benigni (test)", zorder=2)
    ax.scatter(xa, la, s=6, alpha=0.25, color=METHOD_COLORS["attack"],
               label="attacchi (test)", zorder=2)
    if pseudo is not None:
        if ir is not None:
            ax.scatter(xp[~ir], lp[~ir], s=7, alpha=0.30, color="#f0c000",
                       edgecolor="#806000", linewidth=0.2, label="pseudo swap", zorder=2.5)
            ax.scatter(xp[ir], lp[ir], s=7, alpha=0.30, color="#8e44ad",
                       edgecolor="#4a235a", linewidth=0.2, label="pseudo radial", zorder=2.6)
        else:
            ax.scatter(xp, lp, s=7, alpha=0.30, color="#f0c000", edgecolor="#806000",
                       linewidth=0.2, label="pseudo-anomalie (training PA)", zorder=2.5)

    ax.axvline(tau_x, color="black", ls="--", lw=1.4, zorder=3,
               label=r"$\tau_{\mathrm{DAE}}$ (soglia $s_{\mathrm{DAE}}$)")
    ax.plot([tau_x, x1], [theta_and, theta_and], color="black", ls="-", lw=1.8, zorder=3,
            label=r"$\theta_z$ (logit AND, per $x\geq\tau_{\mathrm{DAE}}$)")
    if theta_uni is not None:
        ax.axhline(theta_uni, color=ALERT, ls="-.", lw=1.8, zorder=3,
                   label=r"$\theta_{\mathrm{union}}$ (soglia unione a logit)")
    ax.set_xlabel(r"$\log_{10} s_{\mathrm{DAE}}$ (punteggio anomalia DAE)")
    ax.set_ylabel("logit PA")
    ax.set_title(f"Piano 2D dello score ({dominio}): zone di alert "
                 r"$= R_{\mathrm{AND}} \cup \{\mathrm{logit} > \theta_{\mathrm{union}}\}$ (rec)",
                 fontsize=10)
    handles, _ = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor=ALERT, alpha=0.22, label="zona di alert"))
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8,
              framealpha=0.95)
    fig.tight_layout()
    savefig_close(fig, out_path, dpi=150)


def plot_ablazione_frontiera(frontiera_csv: Path, out_path: Path,
                             results_json: Path = None) -> None:
    """Frontiera dell'ablazione a 4 regole (recall vs FPR-test) + pannelli per-classe
    HOIC/Infilteration con barre di Wilson 95% + MCC. Legge frontiera.csv; ancore e
    supporti dal results.json gemello. Riusa _wilson (sorgente unica dallo stage)."""
    import csv as _csv

    import matplotlib.pyplot as plt

    from lib.secondo_stadio.ablazione import _wilson
    rows = list(_csv.DictReader(open(frontiera_csv)))
    res = json.loads(Path(results_json).read_text()) if results_json else {}
    anchors = res.get("ancore_fpr_test", [])
    supports = res.get("support_classi_test", {})
    rules = ["DAE-solo", "logit-solo", "AND-solo", "AND∪logit"]
    cmap = {"DAE-solo": METHOD_COLORS["DAE"], "logit-solo": METHOD_COLORS["PA"],
            "AND-solo": METHOD_COLORS["AND"], "AND∪logit": METHOD_COLORS["fused"]}
    disp = {"DAE-solo": "DAE-solo", "logit-solo": "logit-solo", "AND-solo": "AND-solo",
            "AND∪logit": r"AND $\cup$ {logit$>\theta$}"}   # mathtext: ∪ manca dal font
    by_rule = {r: [] for r in rules}
    for row in rows:
        by_rule[row["rule"]].append(row)
    panels = [("recall", "Recall (test)", None),
              ("dr_HOIC", "DR HOIC (test)", supports.get("DDOS_attack-HOIC", 0)),
              ("dr_Infilteration", "DR Infilteration (test)",
               supports.get("Infilteration", 0)),
              ("mcc_nat", "MCC (prevalenza nativa del test)", None)]
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (col, ylab, n_cls) in zip(axs.ravel(), panels):
        for r in rules:
            pts = sorted((p for p in by_rule[r] if p["capped"] != "True"),
                         key=lambda p: float(p["fpr_test"]))
            xs = np.array([float(p["fpr_test"]) for p in pts]) * 100
            ys = np.array([float(p[col]) for p in pts])
            if n_cls:
                ci = np.array([_wilson(y, n_cls) for y in ys])
                ax.errorbar(xs, ys, yerr=[ys - ci[:, 0], ci[:, 1] - ys], marker="o",
                            ms=3, lw=1.4, color=cmap[r], label=disp[r], elinewidth=0.8,
                            capsize=1.5, alpha=0.9)
            else:
                ax.plot(xs, ys, marker="o", ms=3, lw=1.5, color=cmap[r], label=disp[r])
            capped = [p for p in by_rule[r] if p["capped"] == "True"]
            if capped:
                p0 = min(capped, key=lambda p: float(p["fpr_test"]))
                ax.plot([float(p0["fpr_test"]) * 100], [float(p0[col])], marker="x",
                        ms=10, mew=2, color=cmap[r])
        for a in anchors:
            ax.axvline(a * 100, color="grey", ls=":", lw=0.7, alpha=0.6)
        ax.set_xscale("log")
        ax.set_xlabel("FPR realizzato di test (%)")
        ax.set_ylabel(ylab)
        ax.grid(True, which="both", alpha=0.3)
    axs.ravel()[0].legend(loc="lower right", fontsize=9, framealpha=0.9)
    fig.suptitle("Ablazione regole di fusione — calibrazione leak-free val->test; linee "
                 "tratteggiate: ancore FPR-test; x: cap AND-solo", fontsize=12)
    fig.tight_layout()
    savefig_close(fig, out_path)


def plot_dr_recovery_per_class(perclass_and: dict, perclass_fused: dict,
                               out_path: Path, preset: str = "rec") -> None:
    """Recupero di DR per classe della fusione rispetto al solo-AND: barre raggruppate
    (AND=nero, fused=rosso) sulle classi ordinate per delta decrescente."""
    import matplotlib.pyplot as plt
    classes = sorted(set(perclass_and) | set(perclass_fused),
                     key=lambda c: (-(perclass_fused.get(c, 0) - perclass_and.get(c, 0)), c))
    a = np.array([perclass_and.get(c, np.nan) for c in classes])
    f = np.array([perclass_fused.get(c, np.nan) for c in classes])
    x = np.arange(len(classes))
    w = 0.4
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(x - w / 2, np.nan_to_num(a), width=w, color=METHOD_COLORS["AND"],
           label="solo-AND", edgecolor="white", linewidth=0.3)
    ax.bar(x + w / 2, np.nan_to_num(f), width=w, color=METHOD_COLORS["fused"],
           label=f"AND u logit ({preset})", edgecolor="white", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Detection rate (test)")
    ax.set_title("Recupero di DR per classe: fusione rispetto al solo-AND "
                 "(classi ordinate per recupero)")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    savefig_close(fig, out_path)


def plot_mcc_bal_vs_pi(op_points: list[dict], out_path: Path, pi_grid=None,
                       pi_ref: float = None) -> None:
    """Curva prevalenza-positiva (NUOVA, fase P7): MCC_bal(pi) in forma chiusa dai tassi
    (TPR, FPR) di ciascun punto operativo — robustezza della conclusione rispetto alla
    prevalenza di deploy assunta. op_points: [{label, fpr, recall}]. Asse x log da 1e-4 a
    0.5; la verticale marca la prevalenza di RIFERIMENTO (nativa)."""
    import matplotlib.pyplot as plt

    from lib.secondo_stadio.constants import PI_REF
    from lib.secondo_stadio.metrics import mcc_bal_pi
    if pi_grid is None:
        pi_grid = np.geomspace(1e-4, 0.5, 200)
    if pi_ref is None:
        pi_ref = PI_REF
    fig, ax = plt.subplots(figsize=(8.5, 6))
    colors = [METHOD_COLORS["AND"], METHOD_COLORS["fused"], "#9467bd", "#2ca02c"]
    for i, op in enumerate(op_points):
        ys = [mcc_bal_pi(op["fpr"], op["recall"], pi) for pi in pi_grid]
        ax.plot(pi_grid, ys, lw=2, color=colors[i % len(colors)],
                label=f"{op['label']} (TPR={op['recall']:.3f}, FPR={op['fpr']:.4f})")
    ax.axvline(pi_ref, color="grey", ls="--", lw=1.2,
               label=f"prevalenza di riferimento (nativa, {pi_ref:.3f})")
    ax.set_xscale("log")
    ax.set_xlabel(r"prevalenza positiva $\pi$ (quota di attacchi)")
    ax.set_ylabel(r"MCC_bal$(\pi)$ (forma chiusa dai tassi)")
    ax.set_title("Curva prevalenza-positiva dei punti operativi\n"
                 "(robustezza rispetto alla prevalenza di deploy assunta)", fontsize=11)
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    savefig_close(fig, out_path, dpi=150)


def plot_score_plane_mode(scores: dict, out_path: Path, *, tau_dae: float, theta_z: float,
                          tau_hi: float, theta_union: float | None = None,
                          ref_thresholds: dict | None = None, points: list | None = None,
                          n_sample: int = 4000, dominio: str = "CSE",
                          title: str | None = None) -> dict:
    """Piano 2D dello score (log10 s_dae x logit_PA) con la zona di alert di una modalita' a TRE
    rami data da soglie ESPLICITE (nessun ricalcolo interno, a differenza di plot_score_plane):
    AND [x >= log10(tau_dae), y >= theta] u DAE-alto [x >= log10(tau_hi)] u (opzionale) union
    [y >= theta_union]. theta_z e theta_union vivono nel piano z-scored (standardizzatore sui
    benigni-train, come build_fusion) e sono riportati al logit grezzo con (mu, sd) stimati da
    `scores`. ref_thresholds = {"tau_dae", "theta_z", "label"} traccia a tratteggio le due soglie
    di una regola di riferimento (es. la regola a due rami); points = [{"s_dae", "logit",
    "label"}] evidenzia vettori specifici. Aggiunta il 2026-09-07 per la revisione del report
    post-verifica; plot_score_plane resta invariata. Ritorna le coordinate tracciate."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from lib.secondo_stadio import fusione as F
    rng = np.random.default_rng(0)

    def sub(a, b):
        idx = rng.choice(len(a), min(n_sample, len(a)), replace=False)
        return np.asarray(a)[idx], np.asarray(b)[idx]

    sb, lb = sub(scores["sdae_bt"], scores["lg_bt"])
    sa, la = sub(scores["sdae_at"], scores["lg_at"])
    xb = np.log10(np.clip(sb, 1e-12, None))
    xa = np.log10(np.clip(sa, 1e-12, None))
    mu, sd = F.fit_standardizer(F.to_u(scores["sdae_tr"], scores["lg_tr"]))
    tau_x = float(np.log10(tau_dae))
    tau_hi_x = float(np.log10(tau_hi))
    theta_raw = float(mu[1] + theta_z * sd[1])
    theta_uni_raw = (float(mu[1] + theta_union * sd[1]) if theta_union is not None
                     and np.isfinite(theta_union) else None)

    fig, ax = plt.subplots(figsize=(9, 7))
    allx = np.concatenate([xb, xa])
    ally = np.concatenate([lb, la])
    x0, x1 = float(allx.min()), float(allx.max())
    y0, y1 = float(ally.min()), float(ally.max())
    xpad, ypad = 0.03 * (x1 - x0), 0.05 * (y1 - y0)
    x0, x1, y0, y1 = x0 - xpad, x1 + xpad, y0 - ypad, y1 + ypad
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)

    ALERT = METHOD_COLORS["fused"]
    ax.fill_between([tau_x, x1], theta_raw, y1, color=ALERT, alpha=0.11, lw=0, zorder=0)
    ax.fill_between([tau_hi_x, x1], y0, y1, color=ALERT, alpha=0.11, lw=0, zorder=0)
    if theta_uni_raw is not None:
        ax.fill_between([x0, x1], theta_uni_raw, y1, color=ALERT, alpha=0.11, lw=0, zorder=0)

    ax.scatter(xb, lb, s=6, alpha=0.25, color=METHOD_COLORS["benign"],
               label="benigni (test)", zorder=2)
    ax.scatter(xa, la, s=6, alpha=0.25, color=METHOD_COLORS["attack"],
               label="attacchi (test)", zorder=2)

    ax.axvline(tau_x, color="black", ls="-", lw=1.4, zorder=3,
               label=r"$\tau_{\mathrm{DAE}}$ (p97, ramo AND)")
    ax.plot([tau_x, x1], [theta_raw, theta_raw], color="black", ls="-", lw=1.8, zorder=3,
            label=r"$\theta_z$ (logit AND, per $x\geq\tau_{\mathrm{DAE}}$)")
    ax.axvline(tau_hi_x, color=ALERT, ls="-", lw=1.6, zorder=3,
               label=r"$\tau_{\mathrm{hi}}$ (p99,8, ramo DAE-alto)")
    if theta_uni_raw is not None:
        ax.axhline(theta_uni_raw, color=ALERT, ls="-.", lw=1.6, zorder=3,
                   label=r"$\theta_{\mathrm{union}}$ (ramo logit)")
    out = {"mu": mu.tolist(), "sd": sd.tolist(), "tau_x": tau_x, "tau_hi_x": tau_hi_x,
           "theta_raw": theta_raw, "theta_union_raw": theta_uni_raw, "ref": None, "points": []}
    if ref_thresholds:
        rx = float(np.log10(ref_thresholds["tau_dae"]))
        ry = float(mu[1] + ref_thresholds["theta_z"] * sd[1])
        lab = ref_thresholds.get("label", "soglie della regola di riferimento")
        ax.axvline(rx, color="#444444", ls="--", lw=1.3, zorder=3, label=lab)
        ax.plot([rx, x1], [ry, ry], color="#444444", ls="--", lw=1.3, zorder=3)
        out["ref"] = {"tau_x": rx, "theta_raw": ry}
    # punti quasi coincidenti: etichette con frecce a offset alternati (sopra/sotto a destra)
    offsets = [(36, 28), (36, -34), (-70, 28), (-70, -34)]
    for i, pt in enumerate(points or []):
        px = float(np.log10(pt["s_dae"]))
        py = float(pt["logit"])
        ax.scatter([px], [py], s=70, marker="D", facecolor="#f0c000", edgecolor="black",
                   linewidth=1.0, zorder=5)
        ax.annotate(pt.get("label", ""), (px, py), xytext=offsets[i % len(offsets)],
                    textcoords="offset points", fontsize=8, zorder=6,
                    arrowprops=dict(arrowstyle="-", color="#444444", lw=0.7),
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#444444", lw=0.5))
        out["points"].append({"x": px, "y": py, "label": pt.get("label", "")})
    ax.set_xlabel(r"$\log_{10} s_{\mathrm{DAE}}$ (punteggio anomalia DAE)")
    ax.set_ylabel("logit PA")
    ax.set_title(title or f"Piano 2D dello score ({dominio}): zona di alert della Modalità A "
                 r"(AND $\cup$ DAE-alto)", fontsize=10)
    handles, _ = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor=ALERT, alpha=0.22, label="zona di alert (Modalità A)"))
    if points:
        handles.append(plt.Line2D([], [], marker="D", ls="", markerfacecolor="#f0c000",
                                  markeredgecolor="black", label="vettori ambigui (test)"))
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8,
              framealpha=0.95)
    fig.tight_layout()
    savefig_close(fig, out_path, dpi=150)
    return out
