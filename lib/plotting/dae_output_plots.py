"""lib/plotting/dae_output_plots.py — figure di CHIUSURA del cap2 (valutazione dell'uscita del DAE #569).

Un solo modulo tematico (no over-segmentazione): box AUC-PR dei modelli LOAO, curve PR/ROC e matrice di
confusione del #569 (seme 2034), e diagnostica dei residui sbiancati (norme L1/L2). Confinato in
lib/plotting/ → RIMOVIBILE in blocco: i driver lo importano con guard, il calcolo gira senza.
"""
import numpy as np

from lib.plotting.base import (BOX_EDGE, BOX_FACE, DPI_DIAG, method_color,
                               savefig_close)
import matplotlib.pyplot as plt  # noqa: E402  (base configura il backend Agg)


def plot_auc_pr_boxplot_models(ap_per_model_ordered, out_path, title="AUC-PR per modello (LOAO)",
                               ylabel="AUC-PR (sui semi)", highlight=None):
    """Un box per modello (AP sui semi), nell'ORDINE dato. ap_per_model_ordered = [(name, [ap,...]), ...];
    modelli senza semi tengono la posizione (box saltato). `highlight` colora un modello (es. il #569)."""
    fig, ax = plt.subplots(figsize=(12, 5))
    labels = [str(name) for name, _ in ap_per_model_ordered]
    data, positions = [], []
    for i, (_, aps) in enumerate(ap_per_model_ordered, 1):
        vals = [float(v) for v in (aps or []) if v is not None and np.isfinite(v)]
        if vals:
            data.append(vals); positions.append(i)
    if data:
        bp = ax.boxplot(data, positions=positions, widths=0.6, patch_artist=True,
                        medianprops=dict(color=BOX_EDGE, linewidth=1.5))
        for pos, patch in zip(positions, bp["boxes"]):
            hit = highlight is not None and labels[pos - 1] == str(highlight)
            patch.set_facecolor(method_color("attack") if hit else BOX_FACE)
            patch.set_edgecolor(BOX_EDGE)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_xlabel("modello"); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); savefig_close(fig, out_path, dpi=DPI_DIAG)


def plot_pr_curve(precision, recall, ap, out_path, title="Curva Precision-Recall — #569 (test)"):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color=method_color("DAE"), lw=2, label=f"AP = {ap:.4f}")
    ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_title(title)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(loc="best")
    fig.tight_layout(); savefig_close(fig, out_path, dpi=DPI_DIAG)


def plot_roc_curve(fpr, tpr, auc_roc, out_path, title="Curva ROC — #569 (test)"):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color=method_color("DAE"), lw=2, label=f"AUC = {auc_roc:.4f}")
    ax.plot([0, 1], [0, 1], color="gray", ls="--", lw=1)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR (recall)"); ax.set_title(title)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(loc="lower right")
    fig.tight_layout(); savefig_close(fig, out_path, dpi=DPI_DIAG)


def plot_confusion_matrix(tp, fp, tn, fn, out_path, title="Matrice di confusione — #569 (test)",
                          metrics=None):
    """2x2 [[tn,fp],[fn,tp]] con conteggi E tassi RIGA-normalizzati (per classe vera): riga "vero
    benigno" -> TNR/FPR, riga "vero attacco" -> FNR/TPR (= FPR/FNR/TPR/TNR standard). Annota anche le
    metriche realizzate su test (dict con mcc/precision/recall/f1/fpr)."""
    M = np.array([[tn, fp], [fn, tp]], dtype=float)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(M, cmap="Blues")
    ax.grid(False)   # l'imshow rinuncia alla griglia globale whitegrid (gridline ai tick = croce nelle celle)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["pred benigno", "pred attacco"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["vero benigno", "vero attacco"])
    thr = M.max() / 2 if M.max() > 0 else 0.5
    row_tot = M.sum(axis=1, keepdims=True)                       # attuali per classe VERA (riga)
    rates = np.divide(M, row_tot, out=np.zeros_like(M), where=row_tot > 0)
    rate_name = [["TNR", "FPR"], ["FNR", "TPR"]]                 # tassi per classe vera
    for (r, c), v in np.ndenumerate(M):
        ax.text(c, r, f"{int(v):,}\n{rate_name[r][c]} {rates[r, c] * 100:.2f}%",
                ha="center", va="center", color="white" if v > thr else "black", fontsize=11)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if metrics:
        txt = "   ".join(f"{k.upper()}={metrics[k]:.4f}" for k in ("mcc", "precision", "recall", "f1", "fpr")
                         if k in metrics and not np.isnan(metrics[k]))  # esclude NaN
        ax.set_xlabel(txt, fontsize=9)
    fig.tight_layout(); savefig_close(fig, out_path, dpi=DPI_DIAG)


def plot_whitened_residual_norms(l1_ben, l1_att, l2_ben, l2_att, tau_l1, tau_l2, out_path,
                                 title="Norme dei residui sbiancati — #569 (test)"):
    """Due pannelli (L1, L2): istogrammi benigno vs attacco, con soglia p99 (calibrata su val benigni)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, ben, att, tau, name in ((axes[0], l1_ben, l1_att, tau_l1, "L1"),
                                    (axes[1], l2_ben, l2_att, tau_l2, "L2")):
        ben = np.asarray(ben, dtype=float); att = np.asarray(att, dtype=float)
        both = np.concatenate([ben, att]) if (len(ben) + len(att)) else np.array([0.0, 1.0])
        bins = np.linspace(float(both.min()), float(np.percentile(both, 99.5)), 80)
        if len(ben):
            ax.hist(ben, bins=bins, density=True, alpha=0.6, color=method_color("benign"), label="benigno")
        if len(att):
            ax.hist(att, bins=bins, density=True, alpha=0.6, color=method_color("attack"), label="attacco")
        ax.axvline(tau, color="black", ls="--", lw=1.2, label=f"soglia p99 = {tau:.3g}")
        ax.set_xlabel(f"norma {name} dei residui sbiancati"); ax.set_ylabel("densità")
        ax.set_title(name); ax.legend(loc="best"); ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout(); savefig_close(fig, out_path, dpi=DPI_DIAG)
