"""Test TDD per la logica pura di tools/loao_ray.py (FASE 3, driver Ray del LOAO).

Copre SOLO le funzioni pure (niente Ray, niente TF):
  - build_loao_jobs:   espande (finalisti × 17 semi) preservando l'ordine dato;
  - build_figure_data: dai record per-(modello,seme) costruisce le strutture delle due figure,
                       NELL'ORDINE ESATTO dato (figura 1 = overall_dr per modello;
                       figura 2 = per-classe per modello).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from loao_ray import build_figure_data, build_loao_jobs  # noqa: E402


# ---- build_loao_jobs ----

def test_build_loao_jobs_count_and_order():
    finalists = [{"trial_num": 569, "ray_dir": "/r/569", "config": {"btl": 16}},
                 {"trial_num": 477, "ray_dir": "/r/477", "config": {"btl": 16}}]
    seeds = [42, 123, 7]
    jobs = build_loao_jobs(finalists, seeds)
    assert len(jobs) == 2 * 3
    # ordine: tutti i semi del 1o finalista, poi del 2o (ordine dei finalisti preservato)
    assert [j["trial_num"] for j in jobs[:3]] == [569, 569, 569]
    assert [j["seed"] for j in jobs[:3]] == [42, 123, 7]
    assert jobs[3]["trial_num"] == 477


# ---- build_figure_data ----

def _records():
    # 2 modelli × 2 semi, 2 classi
    return [
        {"trial_num": 569, "seed": 42, "overall_dr": 0.80, "z_dr": 0.5,
         "dr_by_class": {"Bot": 0.0, "HOIC": 1.0}},
        {"trial_num": 569, "seed": 99, "overall_dr": 0.82, "z_dr": 0.6,
         "dr_by_class": {"Bot": 0.2, "HOIC": 1.0}},
        {"trial_num": 477, "seed": 42, "overall_dr": 0.90, "z_dr": 0.7,
         "dr_by_class": {"Bot": 0.4, "HOIC": 1.0}},
        {"trial_num": 477, "seed": 99, "overall_dr": 0.88, "z_dr": 0.65,
         "dr_by_class": {"Bot": 0.5, "HOIC": 0.9}},
    ]


def test_build_figure_data_overall_preserves_order():
    order = [477, 569]                          # ordine VOLUTAMENTE diverso dai record
    overall, _perclass = build_figure_data(_records(), order)
    assert [lbl for lbl, _ in overall] == ["477", "569"]
    # i valori del 477 sui suoi semi
    assert sorted(dict(overall)["477"]) == [0.88, 0.90]


def test_build_figure_data_perclass_lists_over_seeds():
    order = [569, 477]
    _overall, perclass = build_figure_data(_records(), order)
    assert list(perclass.keys()) == ["569", "477"]      # ordine preservato
    assert sorted(perclass["569"]["Bot"]) == [0.0, 0.2]
    assert sorted(perclass["569"]["HOIC"]) == [1.0, 1.0]


def test_build_figure_data_skips_missing_model():
    order = [569, 999]                          # 999 non ha record
    overall, perclass = build_figure_data(_records(), order)
    labels = [lbl for lbl, _ in overall]
    assert "569" in labels
    # un modello senza record compare con lista vuota (tiene la posizione) oppure è assente:
    # il contratto è che 569 c'è e i suoi dati sono completi
    assert sorted(dict(overall)["569"]) == [0.80, 0.82]
