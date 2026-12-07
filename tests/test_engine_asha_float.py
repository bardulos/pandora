"""Meccanica dei rung ASHA con reduction_factor FLOAT (lib/search/engine.py:191).

Il componente PA (P3, cap3) usa rf=1.5 con grace=4/max_t=8: le promozioni cadono a 4 e
6 semi (rung = grace·rf^k, troncati da max_t). Il motore deve parsare rf come float:
un cast a int degraderebbe 1.5 -> 1 e Ray asserisce reduction_factor > 1. Verificato
su Ray 2.55.1 (AsyncHyperBandScheduler tipizza reduction_factor: float).
"""
import pytest
from ray.tune.schedulers import ASHAScheduler


def _milestones(**kw):
    sched = ASHAScheduler(metric="objective", mode="max", time_attr="seeds_completed", **kw)
    return sorted(r[0] for r in sched._brackets[0]._rungs)


def test_pa_rungs_at_4_and_6_seeds():
    # P3: 8 semi, promozioni a 4 e 6 (grace=4, rf=1.5)
    assert _milestones(max_t=8, grace_period=4, reduction_factor=1.5) == [4.0, 6.0]


def test_sup_single_rung_at_4_seeds():
    # P1: 6 semi, rung unico a 4 (stessa meccanica del DAE cap2)
    assert _milestones(max_t=6, grace_period=4, reduction_factor=2) == [4]


def test_int_degraded_rf_would_crash():
    # documenta il perche' della patch: int(1.5)=1 viola l'assert di Ray
    with pytest.raises(AssertionError):
        ASHAScheduler(metric="objective", mode="max", time_attr="seeds_completed",
                      max_t=8, grace_period=4, reduction_factor=1)
