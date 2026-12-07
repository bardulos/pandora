"""LOAO a riaddestramento del secondo stadio (lib/secondo_stadio/loao.py): semantica di
esclusione dei fold (sup: classe fuori da train+selezione+soglia; pa: fuori da metrica e
sweep), aggregazione per classe, tabelle di confronto, lettura dei record DAE cap2, e un
micro-training end-to-end sulla cache sintetica (integrazione _fit_mlp -> fold -> DR)."""
import json

import numpy as np
import pytest

from lib.secondo_stadio.loao import (aggregate_loao, build_dr_table,
                                     dae_dr_from_records, loao_shared_pa,
                                     loao_shared_sup, train_loao_sup)
from lib.secondo_stadio.sup_search import build_parent_args, setup

EXCL = "SSH-Bruteforce"


@pytest.fixture(scope="module")
def shared(phi_cache_dir):
    pa = build_parent_args({"cache_dir": str(phi_cache_dir),
                            "labels_val": str(phi_cache_dir / "val_Attack.npy"),
                            "es_n_attacks": 15})
    return setup(pa)


def test_loao_shared_sup_excludes_class_everywhere(shared):
    sh = loao_shared_sup(shared, EXCL)
    labs = sh["val_attack"]
    for key in ("att_train", "att_select", "att_es", "train_idx"):
        assert not (labs[sh[key]] == EXCL).any(), key
    # benigni invarianti; train_y ricostruita coerente
    np.testing.assert_array_equal(sh["ben_sel_abs"], shared["ben_sel_abs"])
    assert sh["train_y"].sum() == len(sh["att_train"])
    assert len(sh["train_idx"]) == (shared["train_y"] == 0).sum() + len(sh["att_train"])
    # la classe esisteva davvero: qualcosa e' stato tolto
    assert len(sh["att_train"]) < len(shared["att_train"])
    assert sh["prevalence_sel"] < shared["prevalence_sel"]
    # side-effect-free: lo shared originale e' intatto
    assert (shared["val_attack"][shared["att_train"]] == EXCL).any()


def test_loao_shared_pa_excludes_only_selection(shared):
    sh = loao_shared_pa(shared, EXCL)
    labs = sh["val_attack"]
    assert not (labs[sh["att_es"]] == EXCL).any()
    assert not (labs[sh["att_pos"]] == EXCL).any()
    assert len(sh["att_pos"]) < len(shared["att_pos"])


def test_loao_shared_rejects_bad_class(shared):
    with pytest.raises(ValueError):
        loao_shared_sup(shared, "Benign")
    with pytest.raises(ValueError):
        loao_shared_sup(shared, "ClasseInesistente")


def test_aggregate_loao_stats():
    rows = [{"exclude_class": "A", "seed": 1, "dr": 0.8},
            {"exclude_class": "A", "seed": 2, "dr": 0.6},
            {"exclude_class": "B", "seed": 1, "dr": 1.0}]
    agg = aggregate_loao(rows)
    assert agg["A"]["dr_mean"] == pytest.approx(0.7)
    assert agg["A"]["dr_std"] == pytest.approx(np.std([0.8, 0.6]))
    assert agg["A"]["n_seeds"] == 2
    assert agg["B"]["dr_median"] == pytest.approx(1.0)


def test_build_dr_table_two_and_three_columns():
    dae = {"A": {"dr_mean": 0.5, "dr_std": 0.1}, "B": {"dr_mean": 0.9, "dr_std": 0.0}}
    sup = {"A": {"dr_mean": 0.8, "dr_std": 0.05}, "B": {"dr_mean": 0.95, "dr_std": 0.01}}
    t2 = build_dr_table(dae, sup)
    assert [r["classe"] for r in t2] == ["A", "B"]
    assert t2[0]["delta_ceiling_dae"] == pytest.approx(0.3)
    assert "dr_pa" not in t2[0]
    pa = {"A": {"dr_mean": 0.7, "dr_std": 0.02}}
    t3 = build_dr_table(dae, sup, pa)
    assert t3[0]["delta_pa_dae"] == pytest.approx(0.2)
    assert t3[0]["delta_pa_ceiling"] == pytest.approx(-0.1)
    assert np.isnan(t3[1]["dr_pa"])  # classe B assente dal PA -> NaN, non KeyError


def test_dae_dr_from_records(tmp_path):
    p = tmp_path / "records.jsonl"
    rows = [{"trial_num": 569, "seed": 7, "dr_by_class": {"A": 0.6, "B": 1.0}},
            {"trial_num": 569, "seed": 99, "dr_by_class": {"A": 0.8, "B": 1.0}},
            {"trial_num": 111, "seed": 7, "dr_by_class": {"A": 0.0, "B": 0.0}}]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    out = dae_dr_from_records(p, trial_num=569)
    assert out["A"]["dr_mean"] == pytest.approx(0.7)
    assert out["A"]["n_seeds"] == 2
    assert out["B"]["dr_std"] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        dae_dr_from_records(p, trial_num=999)


def test_train_loao_sup_micro_end_to_end(phi_cache_dir, shared):
    """Micro-training reale (TF, 2 epoche, MLP minuscolo) sulla cache sintetica: verifica la
    STRUTTURA del fold (chiavi, range, soglia finita), non i valori (stocastico)."""
    config = {"h1": 8, "n_layers": 2, "ratio": 0.5, "lr": 1e-3, "dropout": 0.0}
    parent_args = build_parent_args({"cache_dir": str(phi_cache_dir),
                                     "labels_val": str(phi_cache_dir / "val_Attack.npy"),
                                     "es_n_attacks": 15, "max_epochs": 2, "batch": 32})
    res = train_loao_sup(config, 42, shared, parent_args, EXCL)
    assert res["exclude_class"] == EXCL
    assert 0.0 <= res["dr"] <= 1.0
    assert np.isfinite(res["tau"])
    assert res["n_epochs"] == 2               # min_epochs default (10) > 2: filtro inattivo
    assert res["n_class_rows"] == int((shared["val_attack"] == EXCL).sum())
    assert res["filter_reason"] is None


def test_train_loao_pa_micro_end_to_end(phi_cache_dir):
    """Micro-fold PA reale (TF, 2 epoche): la soglia standalone e' scelta SENZA la classe,
    la DR della classe esclusa e' misurata su tutte le sue righe val."""
    from lib.secondo_stadio.loao import train_loao_pa
    from lib.secondo_stadio.pa_search import build_parent_args as pa_args
    from lib.secondo_stadio.pa_search import setup as pa_setup

    parent_args = pa_args({"cache_dir": str(phi_cache_dir),
                           "labels_val": str(phi_cache_dir / "val_Attack.npy"),
                           "mlp_fixed": {"ratio": 0.9, "lr": 1e-3, "dropout": 0.0,
                                         "l2_reg": 1e-6},
                           "es_n_attacks": 15, "max_epochs": 2, "batch": 32})
    shared = pa_setup(parent_args)
    config = {"h1": 8, "n_layers": 2, "delta": 0.5, "alpha_lo": 1.2, "alpha_hi": 3.0}
    res = train_loao_pa(config, 42, shared, parent_args, EXCL)
    assert res["exclude_class"] == EXCL
    assert 0.0 <= res["dr"] <= 1.0
    assert np.isfinite(res["tau_clf"])
    assert -1.0 <= res["mcc_bal_fold"] <= 1.0
    assert res["n_class_rows"] == int((shared["val_attack"] == EXCL).sum())
    assert res["n_epochs"] == 2


def test_pa_loao_driver_helpers(tmp_path):
    """Helper puri del driver P5: summary_from_csv e naming dei job."""
    import sys as _sys
    from pathlib import Path as _P
    _sys.path.insert(0, str(_P(__file__).resolve().parent.parent / "tools"))
    _tool = _P(__file__).resolve().parent.parent / "tools" / "pa_loao_run.py"
    if not _tool.exists():
        pytest.skip(f"fuori dal perimetro pubblicato: {_tool.name}")
    from pa_loao_run import job_path, summary_from_csv

    p = tmp_path / "summary.csv"
    p.write_text("classe,dr_mean,dr_std,dr_median,n_seeds\nA,0.8,0.1,0.8,3\n")
    out = summary_from_csv(p)
    assert out["A"] == {"dr_mean": 0.8, "dr_std": 0.1}
    jp = job_path(tmp_path, "abc123", "Brute_Force_-Web x", 42)
    assert jp.name == "job_abc123_Brute_Force_-Web_x_seed42.json"
