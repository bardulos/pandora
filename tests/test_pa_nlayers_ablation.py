"""tools/pa_nlayers_ablation.py — parti PURE dell'ablazione del numero di layer (cap3).

Copre la sola logica NUOVA e testabile: depth_variants (generazione varianti a meno layer),
normalize_finalists/build_items (assemblaggio), build_row/rank_rows (tabella di ranking),
equivalence_report (giudizio orig-vs-variante-piu'-bassa entro 1 SE). Il ri-addestramento e'
delegato a pa_search.train_one_seed (gia' coperto da test_s2_pa_component) e NON si tocca qui.
"""
import json
import math
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lib.secondo_stadio.model import funnel_widths, h1_from_config
_TOOL = Path(__file__).resolve().parent.parent / "tools" / "pa_nlayers_ablation.py"
if not _TOOL.exists():
    pytest.skip(f"fuori dal perimetro pubblicato: {_TOOL.name}", allow_module_level=True)

from tools.pa_nlayers_ablation import (HP_KEYS, autoselect_finalists,
                                       build_items, build_row, depth_variants,
                                       equivalence_report, normalize_finalists,
                                       paired_se, rank_rows)


def _cfg(n_layers, trial_id="T7"):
    """Config PA realistica (formato redesign 2026-07-03: exp/n_layers/ratio/dropout/lr + gen)."""
    return {"n_layers": n_layers, "exp": 2.0, "ratio": 0.6, "dropout": 0.1, "lr": 5e-4,
            "delta": 0.5, "alpha_lo": 1.2, "alpha_hi": 3.0, "trial_id": trial_id}


# ------------------------------------------------------------ depth_variants ----

def test_depth_variants_nl4_gives_nl3_and_nl2():
    cfg = _cfg(4)
    vs = depth_variants(cfg)
    assert sorted(v["n_layers"] for v in vs) == [2, 3]
    for v in vs:
        assert v["nl_orig"] == 4
        assert v["parent_id"] == "T7"                     # default: dal trial_id del parent
        assert 2 <= v["n_layers"] < 4
        for k in HP_KEYS:                                  # ogni HP IDENTICO al parent
            assert v[k] == cfg[k], k


def test_depth_variants_nl3_gives_only_nl2():
    vs = depth_variants(_cfg(3))
    assert [v["n_layers"] for v in vs] == [2]
    assert vs[0]["nl_orig"] == 3


def test_depth_variants_nl2_gives_nothing():
    assert depth_variants(_cfg(2)) == []


def test_depth_variants_explicit_parent_id_overrides():
    vs = depth_variants(_cfg(4, trial_id="ignored"), parent_id="P99")
    assert all(v["parent_id"] == "P99" for v in vs)


def test_variant_funnel_is_truncated_prefix_of_original():
    """exp e ratio identici -> il funnel della variante e' il PREFISSO troncato dell'originale:
    funnel_widths(h1, k, ratio) == funnel_widths(h1, L, ratio)[:k]."""
    cfg = _cfg(4)
    h1 = h1_from_config(cfg)
    full = funnel_widths(h1, 4, cfg["ratio"])
    for v in depth_variants(cfg):
        k = v["n_layers"]
        hv = h1_from_config(v)
        assert hv == h1                                    # exp identico -> stesso h1
        assert funnel_widths(hv, k, v["ratio"]) == full[:k]


# --------------------------------------------------- normalize / build_items ----

def test_normalize_finalists_both_formats():
    a = normalize_finalists([{"trial_id": "T1", "config": _cfg(3, "T1")}])
    assert a[0]["id"] == "T1" and a[0]["config"]["n_layers"] == 3
    b = normalize_finalists([_cfg(2, "T2")])                # config "piatto" con trial_id dentro
    assert b[0]["id"] == "T2"
    c = normalize_finalists([{"exp": 2.0, "n_layers": 2, "ratio": 0.6, "dropout": 0.0,
                              "lr": 5e-4, "delta": 0.1, "alpha_lo": 1.0, "alpha_hi": 3.0}])
    assert c[0]["id"] == "f0"                               # nessun id -> indice posizionale


def test_build_items_originals_plus_variants_same_plane():
    finalists = [{"id": "A", "config": _cfg(4, "A")}, {"id": "B", "config": _cfg(2, "B")}]
    items = build_items(finalists)
    orig = [it for it in items if it["kind"] == "original"]
    var = [it for it in items if it["kind"] == "variant"]
    assert {it["id"] for it in orig} == {"A", "B"}
    # A (L=4) -> 2 varianti; B (L=2) -> 0
    assert sorted(it["id"] for it in var) == ["A_nl2", "A_nl3"]
    assert all(it["parent_id"] == "A" and it["nl_orig"] == 4 for it in var)


# -------------------------------------------------------- build_row / ranking ----

def _agg(mccbal_mean, mccbal_std, mcc_fpr1=0.7, objective=None):
    return {"objective": objective if objective is not None else mccbal_mean - mccbal_std,
            "n_genuine": 8, "mccbal_mean": mccbal_mean, "mccbal_std": mccbal_std,
            "aucroc_mean": 0.95, "mcc_fpr1_mean": mcc_fpr1}


def test_build_row_columns_and_npar():
    from lib.secondo_stadio.model import count_mlp_params
    it = {"id": "A", "config": _cfg(4, "A"), "parent_id": "A", "nl_orig": 4, "kind": "original"}
    row = build_row(it, _agg(0.80, 0.04))
    for col in ("id", "parent_id", "kind", "n_layers", "nl_orig", "exp", "ratio", "lr",
                "dropout", "delta", "alpha_lo", "alpha_hi", "n_par", "mccbal_mean",
                "mccbal_std", "mcc_fpr1_mean"):
        assert col in row, col
    assert row["n_par"] == count_mlp_params(h1_from_config(it["config"]), 4, 0.6)
    assert row["mccbal_mean"] == pytest.approx(0.80)


def test_rank_rows_by_mccbal_desc_nan_last():
    rows = [{"id": "x", "mccbal_mean": 0.70}, {"id": "y", "mccbal_mean": 0.85},
            {"id": "z", "mccbal_mean": float("nan")}, {"id": "w", "mccbal_mean": 0.78}]
    order = [r["id"] for r in rank_rows(rows)]
    assert order[:3] == ["y", "w", "x"]                     # decrescente
    assert order[-1] == "z"                                 # NaN in coda


# -------------------------------------------------------- equivalence_report ----

def _row(parent, kind, nl, nl_orig, mccbal, std, n_par):
    return {"parent_id": parent, "kind": kind, "n_layers": nl, "nl_orig": nl_orig,
            "mccbal_mean": mccbal, "mccbal_std": std, "n_par": n_par}


def test_paired_se_formula():
    assert paired_se(0.04, 0.05, 8) == pytest.approx(math.sqrt((0.04**2 + 0.05**2) / 8))
    assert math.isnan(paired_se(float("nan"), 0.05, 8))


def test_equivalence_report_lowest_flag_delta_and_se():
    rows = [
        _row("P", "original", 4, 4, 0.80, 0.04, 1000),
        _row("P", "variant", 3, 4, 0.79, 0.03, 700),
        _row("P", "variant", 2, 4, 0.70, 0.05, 400),
    ]
    rep = {r["n_layers_var"]: r for r in equivalence_report(rows, n_seeds=8)}
    # variante nl=3: delta piccolo, entro 1 SE -> i layer extra non "guadagnano il posto"
    r3 = rep[3]
    assert r3["is_lowest"] is False
    assert r3["delta"] == pytest.approx(0.01)
    assert r3["se"] == pytest.approx(math.sqrt((0.04**2 + 0.03**2) / 8))
    assert r3["equivalent_within_1se"] is True
    # variante nl=2 (la piu' bassa): delta grande, oltre 1 SE -> l'originale merita i layer
    r2 = rep[2]
    assert r2["is_lowest"] is True
    assert r2["delta"] == pytest.approx(0.10)
    assert r2["delta_over_se"] == pytest.approx(0.10 / math.sqrt((0.04**2 + 0.05**2) / 8))
    assert r2["equivalent_within_1se"] is False
    assert r2["par_saved_frac"] == pytest.approx(1 - 400 / 1000)


def test_equivalence_report_skips_parents_without_variants():
    rows = [_row("Q", "original", 2, 2, 0.80, 0.04, 400)]   # L=2: nessuna variante
    assert equivalence_report(rows) == []


# ------------------------------------------------------------ property test ----

@settings(max_examples=100, deadline=None)
@given(L=st.integers(min_value=2, max_value=8))
def test_property_num_variants_and_bounds(L):
    """n_varianti == max(0, L-2); tutte con 2 <= n_layers < L; ogni HP identico al parent."""
    cfg = _cfg(L)
    vs = depth_variants(cfg)
    assert len(vs) == max(0, L - 2)
    assert {v["n_layers"] for v in vs} == set(range(2, L))
    for v in vs:
        assert 2 <= v["n_layers"] < L
        assert v["nl_orig"] == L
        for k in HP_KEYS:
            assert v[k] == cfg[k]


# ------------------------------------------------------- autoselect_finalists ----

def _write_trial(search_dir, exp, trial, config, last):
    """Scrive un trial nel layout ray_results/<exp>/<trial>/{params.json,result.json}
    letto da load_records (result.json = JSONL, l'ultima riga e' `last`)."""
    tdir = search_dir / "ray_results" / exp / trial
    tdir.mkdir(parents=True)
    (tdir / "params.json").write_text(json.dumps(config))
    (tdir / "result.json").write_text(
        json.dumps({"seeds_completed": 1, "mccbal_mean": 0.0}) + "\n"
        + json.dumps(last) + "\n")


def test_autoselect_gates_on_8_seeds_and_ranks_by_mccbal(tmp_path):
    """Solo i trial a 8 semi (seeds_completed == len(SEEDS_PA)) sono candidabili; fra questi il
    top-K e' per mccbal_mean DECRESCENTE. Il trial INCOMPLETO (4 semi), pur con MCC piu' alto,
    NON deve entrare — altrimenti si ablerebbe la config sbagliata."""
    sd = tmp_path / "run"
    _write_trial(sd, "exp0", "t_lo", _cfg(4, "t_lo"),
                 {"seeds_completed": 8, "mccbal_mean": 0.80})
    _write_trial(sd, "exp0", "t_hi", _cfg(3, "t_hi"),
                 {"seeds_completed": 8, "mccbal_mean": 0.90})
    _write_trial(sd, "exp0", "t_incompleto", _cfg(2, "t_incompleto"),
                 {"seeds_completed": 4, "mccbal_mean": 0.99})   # MCC alto ma NON a 8 semi
    picked = autoselect_finalists(sd, top_k=5)
    assert [f["id"] for f in picked] == ["t_hi", "t_lo"]        # 8-semi, per MCC desc
    assert all("config" in f and f["config"]["n_layers"] in (3, 4) for f in picked)
    # top_k tronca: solo il migliore
    assert [f["id"] for f in autoselect_finalists(sd, top_k=1)] == ["t_hi"]


# --------------------------------------- pubblicazione nel DB Optuna (#N+) ----

def _item(kind, n_layers, parent_id="T7", nl_orig=4, item_id=None):
    cfg = _cfg(n_layers, trial_id=parent_id)
    return {"id": item_id or (parent_id if kind == "original" else f"{parent_id}_nl{n_layers}"),
            "config": cfg, "parent_id": parent_id, "nl_orig": nl_orig, "kind": kind}


def test_ablation_trial_params_dists_value_attrs():
    from optuna.distributions import CategoricalDistribution, FloatDistribution
    from lib.secondo_stadio import constants as C
    from tools.pa_nlayers_ablation import _ablation_trial
    ft = _ablation_trial(_item("variant", 2, parent_id="T7", nl_orig=4),
                         _agg(0.92, 0.01, objective=0.888))
    assert ft.value == 0.888 and ft.state.name == "COMPLETE"
    assert ft.params["n_layers"] == 2 and ft.params["exp"] == 2.0 and ft.params["lr"] == 5e-4
    # distribuzioni IDENTICHE a pa_search.define_space -> stessi assi in dashboard
    assert ft.distributions["exp"] == FloatDistribution(C.SUP_EXPANSION_LOW, C.SUP_EXPANSION_HIGH)
    assert ft.distributions["n_layers"] == CategoricalDistribution(list(C.SUP_N_LAYERS))
    assert ft.distributions["lr"] == FloatDistribution(C.PA_LR_LOW, C.PA_LR_HIGH, log=True)
    assert ft.user_attrs["is_ablation"] is True and ft.user_attrs["kind"] == "variant"
    assert ft.user_attrs["ablation_of"] == "T7" and ft.user_attrs["nl_orig"] == 4
    assert ft.user_attrs["mccbal_mean"] == 0.92


def test_ablation_trial_nan_metrics_to_none():
    from tools.pa_nlayers_ablation import _ablation_trial
    ft = _ablation_trial(_item("original", 2, parent_id="X", nl_orig=2),
                         _agg(float("nan"), float("nan"), objective=-1.0))
    assert ft.value == -1.0                                     # sentinella finita
    assert ft.user_attrs["mccbal_mean"] is None and ft.user_attrs["mccbal_std"] is None  # JSON-safe


def test_publish_refuses_when_running():
    import optuna
    from tools.pa_nlayers_ablation import publish_to_study
    s = optuna.create_study(direction="maximize")
    s.ask()                                                     # una trial RUNNING
    with pytest.raises(SystemExit):
        publish_to_study(s, [(_item("variant", 2), _agg(0.92, 0.01))])


def test_publish_appends_sequential_numbers_and_tags():
    import optuna
    from tools.pa_nlayers_ablation import publish_to_study
    s = optuna.create_study(direction="maximize")
    for v in (0.5, 0.6, 0.7):                                  # 3 trial COMPLETE preesistenti
        t = s.ask(); s.tell(t, v)
    aggs = [(_item("original", 4), _agg(0.92, 0.01, objective=0.80)),
            (_item("variant", 2), _agg(0.92, 0.01, objective=0.82))]
    n0, n1 = publish_to_study(s, aggs)
    assert (n0, n1) == (3, 5)                                  # aggiunte 2, numerate #3 e #4
    assert s.trials[3].user_attrs["kind"] == "original"
    assert s.trials[4].user_attrs["kind"] == "variant"
    assert s.trials[4].value == 0.82 and s.trials[4].user_attrs["is_ablation"] is True
