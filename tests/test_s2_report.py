"""Parti pure del reporting P1 (tools/sup_search_report.py): filtro dei trial a max_t semi,
n_par in forma chiusa nelle righe, ordinamenti delle tre tabelle e intersezione top-N.
Pattern repo: sys.path.insert(tools) + import delle funzioni pure (niente driver/fANOVA)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

_TOOL = Path(__file__).resolve().parent.parent / "tools" / "sup_search_report.py"
if not _TOOL.exists():
    pytest.skip(f"fuori dal perimetro pubblicato: {_TOOL.name}", allow_module_level=True)

from sup_search_report import (architecture_collisions, build_tables,  # noqa: E402
                               rows_from_records)

from lib.secondo_stadio.model import count_mlp_params, funnel_widths  # noqa: E402


def _rec(tid, obj, mcc, seeds=6, h1=128, n_layers=3, ratio=0.8):
    return {"trial_id": tid,
            "config": {"n_layers": n_layers, "h1": h1, "ratio": ratio,
                       "lr": 1e-3, "dropout": 0.1},
            "last": {"seeds_completed": seeds, "objective": obj,
                     "ap_mean": obj + 0.01, "ap_std": 0.005,
                     "mcc_fpr1_mean": mcc, "mcc_bal_mean": mcc + 0.05,
                     "n_genuine": seeds}}


def test_rows_filter_max_t_and_n_par():
    recs = [_rec("a", 0.90, 0.70), _rec("b", 0.95, 0.60, seeds=4)]  # b potato al rung
    rows = rows_from_records(recs, max_t=6)
    assert [r["trial_id"] for r in rows] == ["a"]
    assert rows[0]["n_par"] == count_mlp_params(128, 3, 0.8)


def test_build_tables_orderings_and_intersection():
    recs = [_rec("a", 0.90, 0.75), _rec("b", 0.94, 0.60),
            _rec("c", 0.92, 0.80), _rec("d", 0.80, 0.85)]
    tables = build_tables(rows_from_records(recs), top=2)
    assert [r["trial_id"] for r in tables["by_ap"]] == ["b", "c", "a", "d"]
    assert [r["trial_id"] for r in tables["by_mcc"]] == ["d", "c", "a", "b"]
    # top-2 AP = {b,c}; top-2 MCC = {d,c} -> intersezione {c}, ordinata per objective
    assert [r["trial_id"] for r in tables["intersection"]] == ["c"]


def test_intersection_empty_when_disjoint():
    recs = [_rec("a", 0.99, 0.10), _rec("b", 0.10, 0.99)]
    tables = build_tables(rows_from_records(recs), top=1)
    assert tables["intersection"] == []


def _row(tid, h1, n_layers, ratio, lr, dropout):
    return {"trial_id": tid, "h1": h1, "n_layers": n_layers, "ratio": ratio,
            "lr": lr, "dropout": dropout, "objective": 0.9,
            "n_par": count_mlp_params(h1, n_layers, ratio)}


def test_architecture_collisions_detects_funnel_plateau():
    # h1=200, n_layers=4: ratio 0.3000 e 0.3049 collassano su (200,60,18,5) (v. MC);
    # 0.80 e' un'architettura distinta. I due collisi hanno lr/dropout diversi -> non ridondanti.
    assert funnel_widths(200, 4, 0.3000) == funnel_widths(200, 4, 0.3049)
    rows = [_row("a", 200, 4, 0.3000, 1e-3, 0.10),
            _row("b", 200, 4, 0.3049, 2e-3, 0.20),   # stessa rete, training diverso
            _row("c", 200, 4, 0.8000, 1e-3, 0.10)]   # rete distinta
    coll = architecture_collisions(rows)
    assert len(coll) == 1
    g = coll[0]
    assert g["n_trials"] == 2
    assert sorted(m["trial_id"] for m in g["members"]) == ["a", "b"]
    assert g["all_train_configs_distinct"] is True
    assert g["widths"] == list(funnel_widths(200, 4, 0.3000))


def test_architecture_collisions_flags_redundant_train_config():
    # patologico: stessa rete E stesso (lr,dropout) -> rete ridondante, va segnalata.
    rows = [_row("a", 200, 4, 0.3000, 1e-3, 0.10),
            _row("b", 200, 4, 0.3049, 1e-3, 0.10)]
    coll = architecture_collisions(rows)
    assert len(coll) == 1 and coll[0]["all_train_configs_distinct"] is False


def test_architecture_collisions_none_when_all_distinct():
    rows = [_row("a", 128, 3, 0.80, 1e-3, 0.1),
            _row("b", 256, 2, 0.50, 2e-3, 0.2)]
    assert architecture_collisions(rows) == []
