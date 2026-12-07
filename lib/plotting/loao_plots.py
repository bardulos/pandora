"""lib/plotting/loao_plots.py — figure LOAO del DAE (repov6, FASE 3). Box plot del detection-rate
per-classe sulla DISTRIBUZIONE dei semi. Stile da base.py. Rimovibile in blocco.

Due figure del piano:
  - plot_dr_by_class_for_model: UN modello, x = classi, box = DR sui semi (le classi bistabili
    Bot/SSH/SQL mostrano box schiacciati agli estremi 0/1 — fenomeno di soglia);
  - plot_dr_overview_split: TUTTI i k' modelli, splittati in blocchi (10+10) per leggibilità, un box
    per modello = distribuzione dei DR-per-classe (copertura aggregata e sua uniformità).
"""
from __future__ import annotations

import math
from pathlib import Path

from lib.plotting.base import BOX_EDGE, BOX_FACE, DPI_DIAG, class_display, savefig_close


def _style_boxes(bp) -> None:
    for b in bp["boxes"]:
        b.set_facecolor(BOX_FACE)
        b.set_alpha(0.6)
        b.set_edgecolor(BOX_EDGE)


def plot_overall_dr_by_model(ordered, out_path: Path, title: str = "") -> None:
    """Figura 1: UN box per modello (= detection-rate COMPLESSIVO, tutte le classi d'attacco
    unite, distribuito sui semi). `ordered` = lista [(label, [overall_dr per seme]), …] NELL'ORDINE
    DATO (preservato 1:1 sull'asse x). I modelli senza semi (lista vuota) saltano il box ma tengono
    la loro posizione/etichetta. Pannello unico, niente raggruppamenti."""
    import matplotlib.pyplot as plt

    labels = [str(lbl) for lbl, _ in ordered]
    data = [list(vals) for _, vals in ordered]
    fig, ax = plt.subplots(figsize=(max(8.0, 0.55 * len(labels)), 5.0))
    pos = [i + 1 for i, d in enumerate(data) if len(d)]      # solo posizioni con dati
    vals = [d for d in data if len(d)]
    if vals:
        _style_boxes(ax.boxplot(vals, positions=pos, widths=0.6, patch_artist=True))
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0.3, len(labels) + 0.7)
    ax.set_xlabel("modello")
    ax.set_ylabel("detection-rate complessivo (distribuzione sui semi)")
    ax.set_title(title or "Detection-rate complessivo per modello (distribuzione sui semi)")
    fig.tight_layout()
    savefig_close(fig, out_path, dpi=DPI_DIAG)


def plot_dr_by_model_for_class(model_to_dr: dict, out_path: Path, order=None,
                               title: str = "",
                               ylabel: str = "detection-rate (distribuzione sui semi)",
                               ylim=(-0.05, 1.05)) -> None:
    """Figura per-CLASSE: x = i modelli (nell'ORDINE dato da `order`), box = distribuzione di una
    metrica di quel modello sui semi. Riusata per il detection-rate (una classe × tutti i modelli) e
    per il multi-seed AUC-PR (passando `ylabel` e `ylim=None`/range custom, scala ≠ 0-1).
    `model_to_dr` = {label_modello: [valori per seme]}. I modelli senza dati saltano il box."""
    import matplotlib.pyplot as plt

    labels = [str(m) for m in (order if order is not None else list(model_to_dr.keys()))]
    data = [list(model_to_dr.get(m, [])) for m in labels]
    fig, ax = plt.subplots(figsize=(max(8.0, 0.55 * len(labels)), 5.0))
    pos = [i + 1 for i, d in enumerate(data) if len(d)]
    vals = [d for d in data if len(d)]
    if vals:
        _style_boxes(ax.boxplot(vals, positions=pos, widths=0.6, patch_artist=True))
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlim(0.3, len(labels) + 0.7)
    ax.set_xlabel("modello")
    ax.set_ylabel(ylabel)
    ax.set_title(title or "Metrica per modello (distribuzione sui semi)")
    fig.tight_layout()
    savefig_close(fig, out_path, dpi=120)


def plot_dr_by_class_for_model(class_to_dr: dict, out_path: Path, title: str = "",
                               ylabel: str = "detection-rate (distribuzione sui semi)",
                               ylim=(-0.05, 1.05)) -> None:
    """Per UN modello: x = classi (ordinate), box = distribuzione di una metrica per-classe sui semi.
    Riusata sia per il detection-rate sia per il Cohen's d (passando `ylabel` e `ylim=None` per
    auto-scale). Le classi con lista vuota sono saltate (nessun dato) senza far crashare."""
    import matplotlib.pyplot as plt

    classes = sorted(class_to_dr.keys())
    data = [list(class_to_dr[c]) for c in classes]
    fig, ax = plt.subplots(figsize=(max(7.0, 0.5 * len(classes)), 5))
    pos = [i + 1 for i, d in enumerate(data) if len(d)]      # solo posizioni con dati
    vals = [d for d in data if len(d)]
    if vals:
        _style_boxes(ax.boxplot(vals, positions=pos, widths=0.6, patch_artist=True))
    ax.set_xticks(range(1, len(classes) + 1))
    ax.set_xticklabels([class_display(c) for c in classes], rotation=90, fontsize=7)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_title(title or "Metrica per-classe — distribuzione sui semi")
    fig.tight_layout()
    savefig_close(fig, out_path, dpi=DPI_DIAG)


def plot_dr_dots_by_class_for_model(class_to_dr: dict, out_path: Path, title: str = "",
                                    ylabel: str = "detection-rate (un punto per seme)",
                                    ylim=(-0.05, 1.05)) -> None:
    """Variante a PUNTI di plot_dr_by_class_for_model: per UN modello, x = classi (ordinate),
    un punto per seme (niente box: i collassi su pochi semi restano visibili come punti isolati
    invece di essere assorbiti dalla geometria del box — regola 1,5·IQR). Offset orizzontali
    DETERMINISTICI per indice di seme (stessa posizione del seme in ogni classe/figura, nessun
    jitter casuale). Le classi con lista vuota sono saltate senza far crashare."""
    import matplotlib.pyplot as plt

    classes = sorted(class_to_dr.keys())
    fig, ax = plt.subplots(figsize=(max(7.0, 0.5 * len(classes)), 5))
    for i, c in enumerate(classes, 1):
        vals = list(class_to_dr[c])
        if not vals:
            continue
        n = len(vals)
        offs = [0.0] if n == 1 else [-0.28 + 0.56 * j / (n - 1) for j in range(n)]
        ax.scatter([i + o for o in offs], vals, s=16, color=BOX_FACE, alpha=0.85,
                   edgecolors=BOX_EDGE, linewidths=0.6, zorder=3)
    ax.set_xticks(range(1, len(classes) + 1))
    ax.set_xticklabels([class_display(c) for c in classes], rotation=90, fontsize=7)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlim(0.3, len(classes) + 0.7)
    ax.set_ylabel(ylabel)
    ax.set_title(title or "Metrica per-classe — un punto per seme")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    savefig_close(fig, out_path, dpi=DPI_DIAG)


def plot_scalar_per_model(ordered, out_path: Path, ylabel: str, title: str = "",
                          ylim=(0.0, 1.02)) -> None:
    """Barre di uno SCALARE per modello (es. Z-DR macro, Z-DR funzionale) nell'ORDINE dato.
    `ordered` = [(label, valore o None), …]. I None (modello mancante) saltano la barra."""
    import matplotlib.pyplot as plt

    labels = [str(lbl) for lbl, _ in ordered]
    fig, ax = plt.subplots(figsize=(max(8.0, 0.55 * len(labels)), 4.6))
    xs = [i for i, (_, v) in enumerate(ordered) if v is not None]
    ys = [v for _, v in ordered if v is not None]
    if xs:
        ax.bar(xs, ys, width=0.7, color=BOX_FACE, edgecolor=BOX_EDGE)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel("modello")
    ax.set_ylabel(ylabel)
    ax.set_title(title or ylabel)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    savefig_close(fig, out_path, dpi=120)


def plot_training_family_curves(curves, out_path: Path, ylabel: str, title: str = "",
                                color: str = "#1f77b4") -> None:
    """Curve di training per-seme di UNA metrica (overlay sottile dei semi + media±1σ in nero).
    `curves` = lista di liste (una per seme, valori per-epoca). Usata per il profilo del vincitore
    congelato (AUC-PR e val_loss per-epoca della famiglia dei 17 semi)."""
    import matplotlib.pyplot as plt
    import numpy as np

    curves = [list(c) for c in curves if c]
    fig, ax = plt.subplots(figsize=(10, 5))
    for c in curves:
        ax.plot(range(1, len(c) + 1), c, alpha=0.30, linewidth=0.8, color=color)
    if curves:
        ml = max(len(c) for c in curves)
        pad = np.full((len(curves), ml), np.nan)
        for j, c in enumerate(curves):
            pad[j, :len(c)] = c
        x = np.arange(1, ml + 1)
        mean = np.nanmean(pad, axis=0)
        std = np.nanstd(pad, axis=0)
        ax.plot(x, mean, color="black", linewidth=2, label=f"media ({len(curves)} semi)")
        ax.fill_between(x, mean - std, mean + std, alpha=0.2, color=color, label="±1σ")
        ax.legend(loc="best")
    ax.set_xlabel("epoca"); ax.set_ylabel(ylabel); ax.set_title(title or ylabel)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    savefig_close(fig, out_path, dpi=120)


def plot_dr_heatmap(matrix, row_labels, col_labels, out_path: Path, title: str = "",
                    cbar_label: str = "detection-rate") -> None:
    """Heatmap generica (righe × colonne), es. seme×classe del detection-rate di un modello.
    `matrix` = 2D (n_row × n_col) di float in [0,1]; NaN ammessi (celle vuote)."""
    import matplotlib.pyplot as plt
    import numpy as np

    M = np.asarray(matrix, dtype=float)
    fig, ax = plt.subplots(figsize=(max(7.0, 0.55 * len(col_labels)),
                                    max(4.0, 0.35 * len(row_labels))))
    im = ax.imshow(M, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels([class_display(c) for c in col_labels], rotation=90, fontsize=7)
    ax.set_yticks(range(len(row_labels))); ax.set_yticklabels(row_labels, fontsize=7)
    fig.colorbar(im, ax=ax, label=cbar_label, fraction=0.025, pad=0.02)
    ax.set_title(title or "Heatmap")
    fig.tight_layout()
    savefig_close(fig, out_path, dpi=DPI_DIAG)


def plot_dr_overview_split(models: dict, out_path: Path, per_block: int = 10,
                           title: str = "") -> None:
    """TUTTI i modelli, splittati in blocchi da `per_block` (es. 10+10). Per ogni modello un box =
    distribuzione dei DR-per-classe → quali modelli coprono meglio e più uniformemente.
    `models` = {label: {classe: dr}} (dr già aggregato sui semi, es. mediana)."""
    import matplotlib.pyplot as plt

    labels = list(models.keys())
    nblocks = max(1, math.ceil(len(labels) / per_block))
    fig, axes = plt.subplots(nblocks, 1, figsize=(max(7.0, 0.6 * per_block), 3.0 * nblocks),
                             squeeze=False)
    for bi in range(nblocks):
        ax = axes[bi][0]
        block = labels[bi * per_block:(bi + 1) * per_block]
        data = [list(models[m].values()) for m in block]
        if data:
            _style_boxes(ax.boxplot(data, widths=0.6, patch_artist=True))
        ax.set_xticks(range(1, len(block) + 1))
        ax.set_xticklabels(block, rotation=45, ha="right", fontsize=7)
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("DR per-classe")
    axes[0][0].set_title(title or "Detection-rate per-classe per modello "
                                  "(distribuzione sulle classi)")
    fig.tight_layout()
    savefig_close(fig, out_path, dpi=120)
