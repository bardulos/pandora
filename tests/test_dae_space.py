"""Test dello spazio di ricerca DAE (lib/dae/space.py): il range di `mid` condizionato
a (exp, btl) garantisce SEMPRE la geometria valida btl < mid < exp, su tutti i corner."""
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lib.dae import constants as C
from lib.dae.objective import is_valid_geometry
from lib.dae.space import mid_range, sample_dae_space


def test_mid_range_corner_small_exp_large_btl():
    lo, hi = mid_range(exp=C.EXP_LOW, btl=C.BTL_HIGH)
    assert lo <= hi
    assert is_valid_geometry(C.EXP_LOW, lo, C.BTL_HIGH)
    assert is_valid_geometry(C.EXP_LOW, hi, C.BTL_HIGH)


@given(st.integers(C.EXP_LOW, C.EXP_HIGH), st.integers(C.BTL_LOW, C.BTL_HIGH))
@settings(max_examples=400, deadline=None)
def test_mid_range_always_yields_valid_geometry(exp, btl):
    lo, hi = mid_range(exp, btl)
    assert lo <= hi                                   # range non vuoto
    for mid in (lo, hi, (lo + hi) // 2):
        assert is_valid_geometry(exp, mid, btl)       # btl < mid < exp per ogni mid ammesso


class FakeTrial:
    """Trial Optuna fittizio: restituisce low / high / midpoint del range richiesto."""
    def __init__(self, mode):
        self.mode = mode
        self.ranges = {}

    def _pick(self, low, high):
        if self.mode == "low":
            return low
        if self.mode == "high":
            return high
        return (low + high) / 2

    def suggest_int(self, name, low, high, **kw):
        self.ranges[name] = (low, high)
        return int(self._pick(low, high))

    def suggest_float(self, name, low, high, **kw):
        self.ranges[name] = (low, high)
        return float(self._pick(low, high))


@pytest.mark.parametrize("mode", ["low", "high", "mid"])
def test_sample_dae_space_in_range_and_valid(mode):
    cfg = sample_dae_space(FakeTrial(mode))
    assert C.EXP_LOW <= cfg["exp"] <= C.EXP_HIGH
    assert C.BTL_LOW <= cfg["btl"] <= C.BTL_HIGH
    assert C.SIGMA_LOW <= cfg["sigma"] <= C.SIGMA_HIGH
    assert C.LR_LOW <= cfg["lr"] <= C.LR_HIGH
    assert is_valid_geometry(cfg["exp"], cfg["mid"], cfg["btl"])


def test_sample_dae_space_records_extended_exp_and_searched_btl():
    t = FakeTrial("low")
    sample_dae_space(t)
    assert t.ranges["exp"] == (40, 256)   # exp allargato (search +200: bordo premuto moderato)
    assert t.ranges["btl"] == (6, 16)     # btl allargato (bordo premuto forte)
