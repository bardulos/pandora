"""Test dei helper puri di selezione (lib/search/selection.py): seeding per-trial
deterministico e gate del vincitore (solo trial con seeds_completed == max_t)."""
import pytest

from lib.search.selection import seed_order_from_trial_id, select_winner


# --------------------------------------------------------- seed_order ----

def test_seed_order_deterministic():
    seeds = [42, 123, 2024, 7, 99, 1337]
    a = seed_order_from_trial_id("a1b2c3d4_0", seeds)
    b = seed_order_from_trial_id("a1b2c3d4_0", seeds)
    assert a == b


def test_seed_order_is_a_permutation():
    seeds = [42, 123, 2024, 7, 99, 1337]
    o = seed_order_from_trial_id("deadbeef_3", seeds)
    assert sorted(o) == sorted(seeds)


def test_seed_order_varies_across_trials():
    seeds = list(range(6))
    orders = {seed_order_from_trial_id(f"{i:08x}_0", seeds) for i in range(30)}
    assert len(orders) > 1   # decorrela il primo seme dalla potatura


# --------------------------------------------------------- select_winner ----

class _T:
    def __init__(self, tid, cfg, last_result):
        self.trial_id = tid
        self.config = cfg
        self.last_result = last_result


class _A:
    def __init__(self, trials):
        self.trials = trials


def test_select_winner_only_full_seed_trials():
    trials = [
        _T("t1", {"exp": 96}, {"objective": 0.80, "seeds_completed": 6}),
        _T("t2", {"exp": 120}, {"objective": 0.90, "seeds_completed": 4}),  # potato: piu' alto ma non eleggibile
        _T("t3", {"exp": 80}, {"objective": 0.70, "seeds_completed": 6}),
    ]
    w = select_winner(_A(trials), "objective", max_t=6, mode="max")
    assert w["trial_id"] == "t1"          # miglior tra seeds_completed==6
    assert w["objective"] == pytest.approx(0.80)
    assert w["n_complete"] == 2
    assert w["n_total"] == 3


def test_select_winner_none_when_no_trial_reaches_max_t():
    trials = [_T("t1", {}, {"objective": 0.9, "seeds_completed": 4})]
    w = select_winner(_A(trials), "objective", max_t=6, mode="max")
    assert w["trial_id"] is None
    assert w["n_complete"] == 0
    assert w["n_total"] == 1


def test_select_winner_ignores_missing_metric():
    trials = [
        _T("t1", {}, {"seeds_completed": 6}),                       # metrica assente
        _T("t2", {}, {"objective": 0.5, "seeds_completed": 6}),
    ]
    w = select_winner(_A(trials), "objective", max_t=6, mode="max")
    assert w["trial_id"] == "t2"
    assert w["n_complete"] == 1
