"""Test di lib/search/warmstart.py — generazione delle config di warm-start (enqueue batch).

Funzioni pure (nessun I/O, nessun Optuna): traslazione di config forti verso la regione
allargata + campionamento random della regione nuova. Tutte le config prodotte devono avere
geometria valida (btl < mid < exp, mid nel range condizionato) ed essere nei nuovi bound.
"""
import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from lib.dae import constants as C
from lib.dae.objective import is_valid_geometry
from lib.dae.space import mid_range
from lib.search.warmstart import (build_enqueue, build_import_trials, random_region,
                                  translate_from_top)


def _fake_completed(n=60, seed=0):
    """Config COMPLETE sintetiche entro i VECCHI bound (btl<=12, exp<=224), con value."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        exp = int(rng.integers(40, 225))
        btl = int(rng.integers(6, 13))
        lo, hi = mid_range(exp, btl)
        mid = int(rng.integers(lo, hi + 1))
        out.append({"exp": exp, "mid": mid, "btl": btl,
                    "sigma": float(rng.uniform(0.01, 0.20)),
                    "lr": float(10 ** rng.uniform(-4, -2)),
                    "value": float(rng.uniform(0.85, 0.95))})
    return out


def _assert_valid(cfg):
    assert C.EXP_LOW <= cfg["exp"] <= C.EXP_HIGH
    assert C.BTL_LOW <= cfg["btl"] <= C.BTL_HIGH
    assert C.SIGMA_LOW <= cfg["sigma"] <= C.SIGMA_HIGH
    assert C.LR_LOW <= cfg["lr"] <= C.LR_HIGH
    lo, hi = mid_range(cfg["exp"], cfg["btl"])
    assert lo <= cfg["mid"] <= hi
    assert is_valid_geometry(cfg["exp"], cfg["mid"], cfg["btl"])


def test_translate_all_valid_and_in_new_region():
    comp = _fake_completed()
    tr = translate_from_top(comp, rng_seed=0)
    assert len(tr) >= 30
    for c in tr:
        _assert_valid(c)
    # almeno una quota tocca la regione nuova (btl>12 oppure exp>224)
    new = [c for c in tr if c["btl"] > 12 or c["exp"] > 224]
    assert len(new) >= len(tr) // 2


def test_translate_preserves_sigma_lr_of_origin():
    # la traslazione sposta i bordi (btl/exp) ma tiene sigma/lr ottimizzati: ogni traslata
    # deve avere (sigma,lr) di QUALCHE config di origine (non inventati)
    comp = _fake_completed()
    origins = {(round(c["sigma"], 6), round(c["lr"], 6)) for c in comp}
    tr = translate_from_top(comp, rng_seed=1)
    for c in tr:
        assert (round(c["sigma"], 6), round(c["lr"], 6)) in origins


def test_random_region_covers_new_space():
    rr = random_region(80, rng_seed=0)
    assert len(rr) == 80
    for c in rr:
        _assert_valid(c)
        assert c["btl"] > 12 or c["exp"] > 224          # OGNI random sta nella regione nuova
    # entrambe le direzioni rappresentate
    assert any(c["btl"] > 12 for c in rr)
    assert any(c["exp"] > 224 for c in rr)


def test_build_enqueue_count_and_reproducible():
    comp = _fake_completed()
    a = build_enqueue(comp, n_random=80, rng_seed=7)
    b = build_enqueue(comp, n_random=80, rng_seed=7)
    assert a == b                                       # riproducibile a seme fisso
    assert len(a) >= 110                                # ~40 traslate + 80 random
    for c in a:
        _assert_valid(c)


def test_build_enqueue_no_exact_duplicates():
    comp = _fake_completed()
    cfgs = build_enqueue(comp, n_random=80, rng_seed=3)
    keys = [(c["exp"], c["mid"], c["btl"], round(c["sigma"], 6), round(c["lr"], 6)) for c in cfgs]
    assert len(keys) == len(set(keys))                  # nessun duplicato esatto


# ---- fuzz testing (hypothesis): geometria valida su input arbitrari ----

@st.composite
def _completed_item(draw):
    # mid VOLUTAMENTE arbitrario (anche fuori range): il clip deve sempre sanarlo
    return {"exp": draw(st.integers(40, 224)), "btl": draw(st.integers(6, 12)),
            "mid": draw(st.integers(1, 300)),
            "sigma": draw(st.floats(C.SIGMA_LOW, C.SIGMA_HIGH)),
            "lr": draw(st.floats(C.LR_LOW, C.LR_HIGH)),
            "value": draw(st.floats(0.5, 1.0))}


@given(st.lists(_completed_item(), min_size=1, max_size=40))
@settings(max_examples=200, deadline=None)
def test_translate_always_valid_fuzz(comp):
    for c in translate_from_top(comp, rng_seed=0):
        _assert_valid(c)


@given(st.integers(1, 120), st.integers(0, 10_000))
@settings(max_examples=150, deadline=None)
def test_random_region_always_valid_fuzz(n, seed):
    for c in random_region(n, rng_seed=seed):
        _assert_valid(c)
        assert c["btl"] > 12 or c["exp"] > 224          # sempre nella regione nuova


def test_enqueue_consumed_via_shared_storage(tmp_path):
    """Il punto delicato dell'integrazione: una config enqueued su uno studio è consumata da un
    ALTRO handle dello stesso storage (come fa OptunaSearch di Ray Tune) e rispettata dallo spazio
    condizionato (mid in mid_range). Optuna+SQLite, niente TF/Ray."""
    import optuna
    from lib.dae.space import sample_dae_space
    optuna.logging.set_verbosity(optuna.logging.CRITICAL)
    url = f"sqlite:///{tmp_path / 's.db'}"
    s1 = optuna.create_study(study_name="t", storage=url, direction="maximize")
    cfg = {"exp": 250, "btl": 15, "mid": 40}            # regione nuova (btl>12 & exp>224)
    s1.enqueue_trial(cfg)
    s2 = optuna.load_study(study_name="t", storage=url)  # handle separato (come OptunaSearch)
    got = sample_dae_space(s2.ask())                      # ask + define-by-run legge gli enqueued
    assert (got["exp"], got["btl"], got["mid"]) == (250, 15, 40)


# ---- import della storia (le 400 trial precedenti come prior del TPE) ----

def test_build_import_trials_preserves_state_value_and_new_bounds():
    import optuna
    recs = [{"params": {"exp": 109, "btl": 12, "mid": 64, "sigma": 0.12, "lr": 0.0002},
             "value": 0.91, "state": "COMPLETE"},
            {"params": {"exp": 68, "btl": 6, "mid": 61, "sigma": 0.12, "lr": 0.0026},
             "value": 0.857, "state": "PRUNED"}]
    fts = build_import_trials(recs)
    s = optuna.create_study(direction="maximize")
    for ft in fts:
        s.add_trial(ft)
    assert [t.state.name for t in s.trials] == ["COMPLETE", "PRUNED"]   # stato preservato, non WAITING
    assert s.trials[0].value == 0.91 and s.trials[1].value == 0.857     # objective preservato
    # distribuzioni RI-DICHIARATE coi NUOVI bound (così il TPE le tratta come il param che campiona ora)
    assert s.trials[0].distributions["exp"].high == C.EXP_HIGH == 256
    assert s.trials[0].distributions["btl"].high == C.BTL_HIGH == 16
    # mid resta condizionato a (exp,btl) del trial
    lo, hi = mid_range(68, 6)
    assert (s.trials[1].distributions["mid"].low, s.trials[1].distributions["mid"].high) == (lo, hi)


def test_import_then_tpe_samples_in_new_bounds():
    import optuna
    recs = [{"params": {"exp": e, "btl": b, "mid": 40, "sigma": 0.1, "lr": 0.001},
             "value": 0.9, "state": "COMPLETE"} for e, b in [(100, 10), (200, 12), (150, 11)]]
    s = optuna.create_study(direction="maximize",
                            sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=0))
    for ft in build_import_trials(recs):
        s.add_trial(ft)
    from lib.dae.space import sample_dae_space
    cfg = sample_dae_space(s.ask())                       # il TPE campiona senza crash, nei nuovi bound
    assert C.EXP_LOW <= cfg["exp"] <= C.EXP_HIGH and C.BTL_LOW <= cfg["btl"] <= C.BTL_HIGH
    _assert_valid(cfg)
