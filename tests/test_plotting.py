"""Smoke test del plotting LOAO (lib/plotting). Confinato e rimovibile: si verifica che le due
figure del piano FASE 3 si generino senza errori e producano un PNG non vuoto (dati sintetici).
"""
from pathlib import Path

import pytest

_PLOTTING = Path(__file__).resolve().parent.parent / "lib" / "plotting"
if not _PLOTTING.exists():
    pytest.skip("fuori dal perimetro pubblicato: lib/plotting/", allow_module_level=True)

from lib.plotting.dae_output_plots import (plot_auc_pr_boxplot_models,
                                           plot_confusion_matrix, plot_pr_curve,
                                           plot_roc_curve,
                                           plot_whitened_residual_norms)
from lib.plotting.loao_plots import (plot_dr_by_class_for_model,
                                     plot_dr_by_model_for_class,
                                     plot_dr_dots_by_class_for_model,
                                     plot_dr_heatmap,
                                     plot_dr_overview_split,
                                     plot_overall_dr_by_model,
                                     plot_scalar_per_model,
                                     plot_training_family_curves)


def test_plot_dr_by_class_for_model(tmp_path):
    # un modello: distribuzione DR sui semi, per classe (incluse bistabili 0/1 secco)
    class_to_dr = {"Bot": [0, 1, 1, 0, 1, 1], "SSH-Bruteforce": [1, 1, 1, 1, 1, 1],
                   "SQL_Injection": [0, 0, 1, 0, 0, 0], "DDOS_attack-HOIC": [1, 1, 1, 1, 1, 1]}
    out = tmp_path / "model1.png"
    plot_dr_by_class_for_model(class_to_dr, out, title="modello e131/b12")
    assert out.exists() and out.stat().st_size > 0


def test_plot_dr_dots_by_class_for_model(tmp_path):
    # variante a punti: 17 punti per classe (bistabile inclusa), classe vuota saltata
    class_to_dr = {"Bot": [0.007] * 4 + [1.0] * 13, "SSH-Bruteforce": [1.0] * 17,
                   "SQL_Injection": [0.012] + [0.8] * 16, "Infilteration": []}
    out = tmp_path / "model_dots.png"
    plot_dr_dots_by_class_for_model(class_to_dr, out, title="modello #569 — punti per seme")
    assert out.exists() and out.stat().st_size > 0


def test_plot_dr_overview_split(tmp_path):
    # 15 modelli × DR medio per classe → figura splittata in blocchi da 10
    classes = ["Bot", "SSH-Bruteforce", "SQL_Injection", "DDOS_attack-HOIC", "Infilteration"]
    models = {f"m{i}": {c: ((i + j) % 7) / 6.0 for j, c in enumerate(classes)} for i in range(15)}
    out = tmp_path / "overview.png"
    plot_dr_overview_split(models, out, per_block=10)
    assert out.exists() and out.stat().st_size > 0


def test_plot_overall_dr_by_model_preserves_order(tmp_path):
    # figura 1: 25 box (un modello ciascuno), box = overall_dr sui semi; ORDINE PRESERVATO
    ordered = [(str(n), [0.5 + 0.01 * (s - 3) for s in range(17)])
               for n in [569, 477, 401, 245, 494]]
    out = tmp_path / "overall.png"
    plot_overall_dr_by_model(ordered, out, title="detection-rate complessivo")
    assert out.exists() and out.stat().st_size > 0


def test_plot_overall_dr_by_model_empty_seedlist(tmp_path):
    # un modello senza semi (lista vuota) non deve far crashare
    ordered = [("569", [0.8, 0.7, 0.9]), ("477", [])]
    out = tmp_path / "overall2.png"
    plot_overall_dr_by_model(ordered, out)
    assert out.exists()


def test_plot_dr_by_model_for_class_preserves_order(tmp_path):
    # figura per-CLASSE: x = modelli (ordine esatto), box = DR di quel modello sui semi
    model_to_dr = {str(n): [0.4 + 0.01 * (s - 8) for s in range(17)]
                   for n in [569, 477, 401, 245, 494]}
    out = tmp_path / "class_Bot.png"
    plot_dr_by_model_for_class(model_to_dr, out, order=["569", "477", "401", "245", "494"],
                               title="Bot — detection per modello")
    assert out.exists() and out.stat().st_size > 0


def test_plot_dr_by_model_for_class_empty_model(tmp_path):
    # un modello senza semi (lista vuota) non deve far crashare, tiene la posizione
    model_to_dr = {"569": [0.8, 0.7, 0.9], "477": []}
    out = tmp_path / "class_x.png"
    plot_dr_by_model_for_class(model_to_dr, out, order=["569", "477"])
    assert out.exists()


def test_plot_scalar_per_model_preserves_order_and_none(tmp_path):
    ordered = [("569", 0.74), ("477", 0.76), ("245", None)]   # None = modello mancante
    out = tmp_path / "zdr_model.png"
    plot_scalar_per_model(ordered, out, ylabel="Z-DR (media sui semi)", title="Z-DR per modello")
    assert out.exists() and out.stat().st_size > 0


def test_plot_dr_heatmap_renders(tmp_path):
    import numpy as np
    M = np.array([[1.0, 0.0, 0.5], [0.9, 0.1, np.nan]])   # 2 semi × 3 classi, NaN ammesso
    out = tmp_path / "heat.png"
    plot_dr_heatmap(M, ["seed42", "seed99"], ["Bot", "SQL", "HOIC"], out, title="seme×classe")
    assert out.exists() and out.stat().st_size > 0


def test_plot_dr_by_class_cohend_ylabel_ylim(tmp_path):
    # riuso per Cohen's d: ylabel custom + ylim auto (None) → non crasha con valori >1
    class_to_d = {"Bot": [1.5, 2.3, 0.8], "SQL": [0.2, 0.1, 3.1]}
    out = tmp_path / "cohend.png"
    plot_dr_by_class_for_model(class_to_d, out, title="Cohen's d #569",
                               ylabel="Cohen's d (distribuzione sui semi)", ylim=None)
    assert out.exists() and out.stat().st_size > 0


def test_plot_training_family_curves(tmp_path):
    # 17 semi, curve di lunghezza variabile (early-stop a epoche diverse)
    curves = [[0.5 + 0.01 * e for e in range(n)] for n in (20, 25, 18, 30, 22)]
    out = tmp_path / "family_ap.png"
    plot_training_family_curves(curves, out, ylabel="AUC-PR", title="famiglia #569")
    assert out.exists() and out.stat().st_size > 0


def test_plot_training_family_curves_empty(tmp_path):
    out = tmp_path / "empty.png"
    plot_training_family_curves([], out, ylabel="AUC-PR")
    assert out.exists()


def test_plotting_handles_empty_class(tmp_path):
    # classe senza dati (lista vuota) non deve far crashare
    class_to_dr = {"Bot": [1, 1, 0], "Brute_Force_-Web": []}
    out = tmp_path / "m2.png"
    plot_dr_by_class_for_model(class_to_dr, out)
    assert out.exists()


# ---- dae_output_plots: chiusura cap2 (valutazione uscita DAE #569) ----

def test_plot_auc_pr_boxplot_models(tmp_path):
    ordered = [(str(n), [0.9 + 0.005 * (s - 8) for s in range(17)]) for n in [569, 477, 401, 245]]
    out = tmp_path / "boxap.png"
    plot_auc_pr_boxplot_models(ordered, out, highlight=569)
    assert out.exists() and out.stat().st_size > 0


def test_plot_auc_pr_boxplot_models_empty(tmp_path):
    ordered = [("569", [0.9, 0.91, 0.92]), ("477", [])]   # un modello senza semi tiene la posizione
    out = tmp_path / "boxap2.png"
    plot_auc_pr_boxplot_models(ordered, out)
    assert out.exists()


def test_plot_pr_and_roc_curves(tmp_path):
    import numpy as np
    rec = np.linspace(0, 1, 50); prec = 1 - 0.3 * rec
    plot_pr_curve(prec, rec, 0.947, tmp_path / "pr.png")
    assert (tmp_path / "pr.png").exists()
    fpr = np.linspace(0, 1, 50); tpr = np.sqrt(fpr)
    plot_roc_curve(fpr, tpr, 0.93, tmp_path / "roc.png")
    assert (tmp_path / "roc.png").exists()


def test_plot_confusion_matrix(tmp_path):
    out = tmp_path / "cm.png"
    plot_confusion_matrix(tp=800, fp=300, tn=29700, fn=200, out_path=out,
                          metrics=dict(mcc=0.72, precision=0.73, recall=0.80, f1=0.76, fpr=0.01))
    assert out.exists() and out.stat().st_size > 0


def test_plot_whitened_residual_norms(tmp_path):
    import numpy as np
    rng = np.random.default_rng(0)
    l1b, l1a = rng.normal(1.0, 0.2, 1000), rng.normal(2.0, 0.5, 500)
    l2b, l2a = rng.normal(1.0, 0.3, 1000), rng.normal(6.0, 1.0, 500)
    out = tmp_path / "norms.png"
    plot_whitened_residual_norms(l1b, l1a, l2b, l2a, 1.4, 11.9, out)
    assert out.exists() and out.stat().st_size > 0


# ---- figure del secondo stadio (P7): smoke su dati sintetici -> PNG non vuoto ----

def test_secondo_stadio_plots_smoke(tmp_path):
    import json

    import numpy as np

    from lib.plotting.secondo_stadio_plots import (plot_ablazione_frontiera,
                                                   plot_dr_recovery_per_class,
                                                   plot_mcc_bal_vs_pi)

    plot_mcc_bal_vs_pi([{"label": "rec", "fpr": 0.01, "recall": 0.8},
                        {"label": "andonly", "fpr": 0.005, "recall": 0.6}],
                       tmp_path / "pi.png")
    assert (tmp_path / "pi.png").stat().st_size > 0

    plot_dr_recovery_per_class({"A": 0.5, "B": 0.9}, {"A": 0.8, "B": 0.9},
                               tmp_path / "rec.png")
    assert (tmp_path / "rec.png").stat().st_size > 0

    rows = ["rule,fpr_target_val,theta_val,capped,fpr_test,recall,mcc_nat,mcc_bil,"
            "dr_HOIC,dr_Infilteration"]
    for rule in ("DAE-solo", "logit-solo", "AND-solo", "AND∪logit"):
        for i, t in enumerate((0.005, 0.01, 0.02)):
            rows.append(f"{rule},{t},0.0,False,{t * (1 + i * 0.1)},{0.5 + i * 0.1},"
                        f"0.4,0.5,0.7,0.1")
    (tmp_path / "frontiera.csv").write_text("\n".join(rows))
    (tmp_path / "results.json").write_text(json.dumps(
        {"ancore_fpr_test": [0.01], "support_classi_test":
         {"DDOS_attack-HOIC": 100, "Infilteration": 50}}))
    plot_ablazione_frontiera(tmp_path / "frontiera.csv", tmp_path / "abl.png",
                             results_json=tmp_path / "results.json")
    assert (tmp_path / "abl.png").stat().st_size > 0
