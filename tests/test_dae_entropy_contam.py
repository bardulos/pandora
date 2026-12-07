"""Test WP-3a bis — funzioni pure di tools/dae_entropy_contam.py (no TF).

Copre: rate di contaminazione (semantica REPLACE), split anti-leak a 3 vie (disgiunzione,
determinismo, nesting su r), schedule di iniezione (dispersione, ri-randomizzazione
per-epoca), entropia della loss (invarianza di scala, casi degeneri), l'algoritmo EntropyStop
(curve sintetiche a esito noto), gli indici di D_eval (proporzioni, disgiunzione, nesting), e
le funzioni di analisi offline (Pearson, TV/range, griglia, regola di decisione del pilota).

Pattern repo: sys.path.insert(tools) + import delle sole funzioni pure numpy."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
_TOOL = Path(__file__).resolve().parent.parent / "tools" / "dae_entropy_contam.py"
if not _TOOL.exists():
    pytest.skip(f"fuori dal perimetro pubblicato: {_TOOL.name}", allow_module_level=True)

from dae_entropy_contam import (  # noqa: E402
    _MmapView,
    analyze_group,
    build_deval_indices,
    build_injection_schedule,
    compute_loss_entropy,
    decide_pilot,
    discover_grid_cells,
    discover_groups,
    entropystop_select,
    evaluate_run,
    load_runs,
    load_weights_npz,
    mean_std_padded,
    n_attacks_for_rate,
    pearson,
    pick_verification_target,
    save_weights_npz,
    split_attack_positions,
    tv_over_range,
)


# ---------------------------------------------------------------- n_attacks_for_rate
def test_n_attacks_valori_attesi():
    # tabella pinnata nel piano (semantica REPLACE, round(r*n_benign))
    n = 13_845_915
    assert n_attacks_for_rate(n, 0.001) == 13_846
    assert n_attacks_for_rate(n, 0.005) == 69_230
    assert n_attacks_for_rate(n, 0.01) == 138_459
    assert n_attacks_for_rate(n, 0.02) == 276_918
    assert n_attacks_for_rate(n, 0.05) == 692_296


def test_n_attacks_zero_a_rate_zero():
    assert n_attacks_for_rate(1000, 0.0) == 0


def test_n_attacks_rate_invalido():
    with pytest.raises(ValueError):
        n_attacks_for_rate(1000, -0.1)
    with pytest.raises(ValueError):
        n_attacks_for_rate(1000, 1.0)


@settings(max_examples=100, deadline=None)
@given(st.integers(min_value=1, max_value=10_000_000), st.floats(min_value=0.0, max_value=0.999))
def test_fuzz_n_attacks_monotono_e_limitato(n_benign, r):
    n = n_attacks_for_rate(n_benign, r)
    assert 0 <= n <= n_benign
    # monotonia in r: un rate maggiore non produce meno attacchi
    n_hi = n_attacks_for_rate(n_benign, min(r + 0.01, 0.999))
    assert n_hi >= n


# ---------------------------------------------------------------- split_attack_positions
def test_split_disgiunto_e_unione_corretta():
    att_pos = np.arange(1000, 2000)  # 1000 posizioni
    s = split_attack_positions(att_pos, n_pool=500, n_eval_out=200, split_seed=0)
    pool, eval_out, oracle = s["contam_pool"], s["eval_out"], s["oracle_att"]
    assert len(pool) == 500 and len(eval_out) == 200 and len(oracle) == 300
    all_idx = np.concatenate([pool, eval_out, oracle])
    assert len(np.unique(all_idx)) == 1000  # disgiunti, nessuna ripetizione
    assert set(all_idx.tolist()) == set(att_pos.tolist())  # unione = att_pos esatto


def test_split_deterministico_stesso_seed():
    att_pos = np.arange(5000)
    s1 = split_attack_positions(att_pos, 1000, 500, split_seed=7)
    s2 = split_attack_positions(att_pos, 1000, 500, split_seed=7)
    assert np.array_equal(s1["contam_pool"], s2["contam_pool"])
    assert np.array_equal(s1["eval_out"], s2["eval_out"])
    assert np.array_equal(s1["oracle_att"], s2["oracle_att"])


def test_split_troppo_piccolo_solleva():
    att_pos = np.arange(100)
    with pytest.raises(ValueError):
        split_attack_positions(att_pos, n_pool=80, n_eval_out=50, split_seed=0)


@settings(max_examples=60, deadline=None)
@given(st.integers(min_value=200, max_value=5000), st.integers(min_value=0, max_value=1000))
def test_fuzz_split_sempre_disgiunto(n_att, seed):
    att_pos = np.arange(n_att)
    n_pool = n_att // 3
    n_eval_out = n_att // 6
    if n_pool + n_eval_out >= n_att:
        return
    s = split_attack_positions(att_pos, n_pool, n_eval_out, seed)
    pool_set = set(s["contam_pool"].tolist())
    eval_set = set(s["eval_out"].tolist())
    oracle_set = set(s["oracle_att"].tolist())
    assert pool_set.isdisjoint(eval_set)
    assert pool_set.isdisjoint(oracle_set)
    assert eval_set.isdisjoint(oracle_set)


def test_split_nesting_prefisso_su_r():
    """Invariante anti-leak centrale del piano: contam_pool[:n(r)] per r piccoli e' un
    PREFISSO di contam_pool[:n(r')] per r'>r — lo stesso split serve a tutto lo sweep."""
    att_pos = np.arange(2_000_000)
    s = split_attack_positions(att_pos, n_pool=700_000, n_eval_out=25_000, split_seed=0)
    pool = s["contam_pool"]
    n_benign = 13_845_915
    for r_lo, r_hi in [(0.001, 0.005), (0.005, 0.01), (0.01, 0.02), (0.02, 0.05)]:
        n_lo = n_attacks_for_rate(n_benign, r_lo)
        n_hi = n_attacks_for_rate(n_benign, r_hi)
        assert n_lo < n_hi <= len(pool)
        assert np.array_equal(pool[:n_lo], pool[:n_hi][:n_lo])  # prefisso esatto


@settings(max_examples=40, deadline=None)
@given(st.integers(min_value=200, max_value=3000), st.integers(min_value=0, max_value=500))
def test_fuzz_split_invariante_anti_leak_su_r(n_att, seed):
    """Per ogni r dello sweep dichiarato, contam_pool[:n(r)] resta disgiunto da
    eval_out e oracle_att (l'invariante che il piano richiede esplicitamente)."""
    att_pos = np.arange(n_att)
    n_pool = n_att // 2
    n_eval_out = n_att // 8
    if n_pool + n_eval_out >= n_att or n_pool < 10:
        return
    s = split_attack_positions(att_pos, n_pool, n_eval_out, seed)
    protected = set(s["eval_out"].tolist()) | set(s["oracle_att"].tolist())
    for frac in (0.1, 0.3, 0.5, 0.8, 1.0):
        n = int(n_pool * frac)
        contam = set(s["contam_pool"][:n].tolist())
        assert contam.isdisjoint(protected)


# ---------------------------------------------------------------- build_injection_schedule
def test_schedule_conteggio_esatto():
    sched = build_injection_schedule(n_blocks=10, batch=512, n_attacks=50, seed=1, epoch=0)
    total = sum(len(v) for v in sched.values())
    assert total == 50  # ogni attacco usato esattamente una volta


def test_schedule_dispersione_uniforme():
    # 100 attacchi su 100 blocchi -> ~1 per blocco, mai concentrati
    sched = build_injection_schedule(n_blocks=100, batch=512, n_attacks=100, seed=1, epoch=0)
    counts_per_block = [len(sched.get(b, [])) for b in range(100)]
    assert max(counts_per_block) <= 2  # nessun blocco sovraccarico
    assert sum(1 for c in counts_per_block if c > 0) >= 90  # dispersi sulla maggior parte dei blocchi


def test_schedule_posizioni_valide():
    sched = build_injection_schedule(n_blocks=20, batch=64, n_attacks=30, seed=3, epoch=0)
    for block_ord, entries in sched.items():
        for pos, a_idx in entries:
            assert 0 <= pos < 64
            assert 0 <= a_idx < 30
            assert 0 <= block_ord < 20


def test_schedule_deterministico():
    s1 = build_injection_schedule(50, 512, 200, seed=42, epoch=5)
    s2 = build_injection_schedule(50, 512, 200, seed=42, epoch=5)
    assert s1 == s2


def test_schedule_epoche_diverse_rimescolano():
    s1 = build_injection_schedule(50, 512, 200, seed=42, epoch=0)
    s2 = build_injection_schedule(50, 512, 200, seed=42, epoch=1)
    assert s1 != s2  # ri-randomizzazione per-epoca: assegnazioni diverse


def test_schedule_zero_attacchi():
    sched = build_injection_schedule(10, 512, 0, seed=0, epoch=0)
    assert sched == {}


def test_schedule_troppi_attacchi_solleva():
    with pytest.raises(ValueError):
        build_injection_schedule(n_blocks=2, batch=10, n_attacks=100, seed=0, epoch=0)


@settings(max_examples=60, deadline=None)
@given(st.integers(min_value=1, max_value=50), st.integers(min_value=1, max_value=128),
      st.integers(min_value=0, max_value=10_000))
def test_fuzz_schedule_conteggio_e_posizioni(n_blocks, batch, seed):
    n_attacks = min(n_blocks * batch, max(1, (n_blocks * batch) // 3))
    sched = build_injection_schedule(n_blocks, batch, n_attacks, seed, epoch=0)
    total = sum(len(v) for v in sched.values())
    assert total == n_attacks
    attack_ids = set()
    for entries in sched.values():
        for pos, a_idx in entries:
            assert 0 <= pos < batch
            attack_ids.add(a_idx)
    assert attack_ids == set(range(n_attacks))  # ogni indice attacco usato esattamente 1 volta


# ---------------------------------------------------------------- compute_loss_entropy
def test_entropy_uniforme_vale_log_n():
    v = np.ones(100)
    H, S = compute_loss_entropy(v)
    assert H == pytest.approx(np.log(100), abs=1e-9)
    assert S == pytest.approx(100.0)


def test_entropy_concentrata_vale_zero():
    v = np.zeros(50)
    v[0] = 1.0
    H, S = compute_loss_entropy(v)
    assert H == pytest.approx(0.0, abs=1e-9)


def test_entropy_invarianza_di_scala():
    rng = np.random.default_rng(0)
    v = rng.uniform(0.1, 10.0, size=200)
    H1, _ = compute_loss_entropy(v)
    H2, _ = compute_loss_entropy(v * 37.0)  # scala arbitraria positiva
    assert H1 == pytest.approx(H2, abs=1e-9)


def test_entropy_array_vuoto():
    H, S = compute_loss_entropy(np.array([]))
    assert H == 0.0 and S == 0.0


def test_entropy_somma_zero_no_nan():
    H, S = compute_loss_entropy(np.zeros(10))
    assert H == 0.0 and S == 0.0
    assert not np.isnan(H)


def test_entropy_negativa_solleva():
    with pytest.raises(ValueError):
        compute_loss_entropy(np.array([1.0, -0.5, 2.0]))


@settings(max_examples=150, deadline=None)
@given(st.lists(st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
              min_size=1, max_size=200))
def test_fuzz_entropy_finita_e_non_negativa(v):
    H, S = compute_loss_entropy(np.array(v))
    assert np.isfinite(H)
    assert H >= -1e-9  # l'entropia di Shannon e' >= 0 (tolleranza float)
    if S > 0:
        n_nonzero = sum(1 for x in v if x > 0)
        assert H <= np.log(max(n_nonzero, 1)) + 1e-6  # bound superiore: log(n) per uniforme


@settings(max_examples=80, deadline=None)
@given(st.lists(st.floats(min_value=1e-6, max_value=1e3, allow_nan=False, allow_infinity=False),
              min_size=2, max_size=100),
      st.floats(min_value=1e-3, max_value=1e3))
def test_fuzz_entropy_invarianza_di_scala_generale(v, c):
    v = np.array(v)
    H1, _ = compute_loss_entropy(v)
    H2, _ = compute_loss_entropy(v * c)
    assert H1 == pytest.approx(H2, rel=1e-6, abs=1e-9)


# ---------------------------------------------------------------- entropystop_select
def test_entropystop_monotona_decrescente_mai_stop():
    # curva sempre migliorativa: nessuno stallo, ritorna best-so-far = ultima epoca
    curve = list(np.linspace(10.0, 1.0, 30))
    ep = entropystop_select(curve, k=5, r_down=0.05)
    assert ep == 29  # ultima epoca (nessun patience-stall abbastanza a lungo)


def test_entropystop_a_v_ferma_dopo_stallo():
    # scende, tocca un minimo netto a ep10, poi risale: deve fermarsi vicino al minimo
    down = list(np.linspace(10.0, 1.0, 11))
    up = list(np.linspace(1.5, 10.0, 20))
    curve = down + up
    ep = entropystop_select(curve, k=5, r_down=0.05)
    assert 8 <= ep <= 11  # il minimo vero e' a indice 10 (down[-1]=1.0)


def test_entropystop_miglioramenti_sotto_soglia_non_resettano():
    # discesa cosi' rumorosa che il rapporto (e_min-e_j)/G non supera mai r_down alto
    rng = np.random.default_rng(0)
    curve = list(10.0 + rng.normal(0, 5.0, size=40))  # rumore puro, nessun trend
    ep = entropystop_select(curve, k=3, r_down=0.9)  # soglia altissima: quasi mai accettata
    assert 0 <= ep < 40  # non solleva, ritorna un'epoca valida (best-so-far)


def test_entropystop_patience_esatta_scatta():
    # minimo a ep0, poi k=3 epoche piatte -> stop a patience=3, ritorna ep0
    curve = [1.0, 1.0, 1.0, 1.0]
    ep = entropystop_select(curve, k=3, r_down=0.01)
    assert ep == 0


def test_entropystop_storia_singola():
    ep = entropystop_select([5.0], k=3, r_down=0.05)
    assert ep == 0


def test_entropystop_k_invalido_solleva():
    with pytest.raises(ValueError):
        entropystop_select([1.0, 2.0], k=0, r_down=0.05)


def test_entropystop_r_down_invalido_solleva():
    with pytest.raises(ValueError):
        entropystop_select([1.0, 2.0], k=3, r_down=1.5)
    with pytest.raises(ValueError):
        entropystop_select([1.0, 2.0], k=3, r_down=0.0)


def test_entropystop_storia_vuota_solleva():
    with pytest.raises(ValueError):
        entropystop_select([], k=3, r_down=0.05)


@settings(max_examples=100, deadline=None)
@given(st.lists(st.floats(min_value=0.0, max_value=1e3, allow_nan=False, allow_infinity=False),
              min_size=1, max_size=80),
      st.integers(min_value=1, max_value=30), st.floats(min_value=0.01, max_value=0.99))
def test_fuzz_entropystop_epoca_sempre_valida(curve, k, r_down):
    ep = entropystop_select(curve, k, r_down)
    assert 0 <= ep < len(curve)  # l'epoca ritornata e' sempre un indice valido della storia


# ---------------------------------------------------------------- build_deval_indices
# Range REALMENTE disgiunti in tutti i test (come nella realtà: eval_out = posizioni di
# attacco, benign_val = posizioni di benigno, sono partizioni distinte di val_y).
def test_deval_proporzioni_esatte():
    eval_out = np.arange(1_000_000, 1_001_000)   # 1000 outlier disponibili
    benign_val = np.arange(0, 500_000)            # ampio pool benigno, non sovrapposto
    in_idx, out_idx = build_deval_indices(eval_out, benign_val, n_eval=1000, r=0.05, eval_seed=0)
    assert len(out_idx) == 50   # round(0.05*1000)
    assert len(in_idx) == 950


def test_deval_disgiunzione_da_sorgenti():
    eval_out = np.arange(1_000_000, 1_000_500)
    benign_val = np.arange(0, 1000)
    in_idx, out_idx = build_deval_indices(eval_out, benign_val, n_eval=200, r=0.1, eval_seed=0)
    assert set(out_idx.tolist()).issubset(set(eval_out.tolist()))
    assert set(in_idx.tolist()).issubset(set(benign_val.tolist()))
    assert set(in_idx.tolist()).isdisjoint(set(out_idx.tolist()))


def test_deval_deterministico():
    eval_out = np.arange(1_000_000, 1_001_000)
    benign_val = np.arange(0, 100_000)
    r1 = build_deval_indices(eval_out, benign_val, 500, 0.02, eval_seed=7)
    r2 = build_deval_indices(eval_out, benign_val, 500, 0.02, eval_seed=7)
    assert np.array_equal(r1[0], r2[0]) and np.array_equal(r1[1], r2[1])


def test_deval_richiesta_eccessiva_solleva():
    eval_out = np.arange(10)
    benign_val = np.arange(1000)
    with pytest.raises(ValueError):
        build_deval_indices(eval_out, benign_val, n_eval=1000, r=0.5, eval_seed=0)


@settings(max_examples=60, deadline=None)
@given(st.integers(min_value=100, max_value=5000), st.floats(min_value=0.0, max_value=0.2),
      st.integers(min_value=0, max_value=500))
def test_fuzz_deval_proporzioni_e_disgiunzione(n_eval, r, seed):
    # range REALMENTE disgiunti (come nella realtà: posizioni di attacco vs posizioni di
    # benigno sono partizioni distinte di val_y, non intervalli sovrapposti)
    eval_out = np.arange(20_000, 40_000)
    benign_val = np.arange(500_000, 1_000_000)
    in_idx, out_idx = build_deval_indices(eval_out, benign_val, n_eval, r, seed)
    assert len(in_idx) + len(out_idx) == n_eval
    assert set(in_idx.tolist()).isdisjoint(set(out_idx.tolist()))


# ---------------------------------------------------------------- pearson
def test_pearson_perfettamente_correlato():
    assert pearson([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)


def test_pearson_perfettamente_anticorrelato():
    assert pearson([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_pearson_costante_e_nan():
    assert np.isnan(pearson([1, 1, 1], [1, 2, 3]))
    assert np.isnan(pearson([1], [1]))


@settings(max_examples=100, deadline=None)
@given(st.lists(st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
              min_size=2, max_size=50),
      st.lists(st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
              min_size=2, max_size=50))
def test_fuzz_pearson_in_range(x, y):
    n = min(len(x), len(y))
    r = pearson(x[:n], y[:n])
    assert np.isnan(r) or -1.0 - 1e-9 <= r <= 1.0 + 1e-9


# ---------------------------------------------------------------- tv_over_range
def test_tv_costante_vale_zero():
    assert tv_over_range([3.0, 3.0, 3.0, 3.0]) == 0.0


def test_tv_monotona_vale_uno():
    # curva monotona: il percorso coincide esattamente col range netto
    assert tv_over_range(list(np.linspace(10.0, 1.0, 30))) == pytest.approx(1.0)
    assert tv_over_range(list(np.linspace(1.0, 10.0, 15))) == pytest.approx(1.0)


def test_tv_oscillante_grande():
    curve = [0.0, 10.0, 0.0, 10.0, 0.0, 10.0]  # oscilla sull'intero range ogni step
    assert tv_over_range(curve) == pytest.approx(5.0)  # TV=50, range=10


def test_tv_curva_troppo_corta():
    assert tv_over_range([5.0]) == 0.0
    assert tv_over_range([]) == 0.0


def test_tv_invarianza_scala_e_traslazione():
    rng = np.random.default_rng(0)
    curve = list(rng.uniform(1.0, 20.0, size=50))
    base = tv_over_range(curve)
    scaled = tv_over_range([c * 3.0 for c in curve])
    shifted = tv_over_range([c + 100.0 for c in curve])
    assert base == pytest.approx(scaled, rel=1e-9)
    assert base == pytest.approx(shifted, rel=1e-9)


@settings(max_examples=100, deadline=None)
@given(st.lists(st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
              min_size=0, max_size=100))
def test_fuzz_tv_non_negativo_e_finito(curve):
    t = tv_over_range(curve)
    assert np.isfinite(t)
    assert t >= 0.0


# ---------------------------------------------------------------- mean_std_padded (griglia media±ombra)
def test_mean_std_padded_stessa_lunghezza():
    x, mean, std = mean_std_padded([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
    assert list(x) == [0, 1, 2]
    assert np.allclose(mean, [2.0, 3.0, 4.0])
    assert np.allclose(std, [1.0, 1.0, 1.0])


def test_mean_std_padded_curve_ineguali_pad_con_nan():
    # la piu' corta si ferma a idx1: da idx2 la media/std sono sul solo valore rimasto (std=0)
    x, mean, std = mean_std_padded([[1.0, 2.0, 3.0], [1.0, 2.0]])
    assert list(x) == [0, 1, 2]
    assert np.allclose(mean, [1.0, 2.0, 3.0])
    assert np.allclose(std, [0.0, 0.0, 0.0])


def test_mean_std_padded_singola_curva_std_zero():
    x, mean, std = mean_std_padded([[5.0, 6.0, 7.0]])
    assert np.allclose(mean, [5.0, 6.0, 7.0])
    assert np.allclose(std, [0.0, 0.0, 0.0])


# ---------------------------------------------------------------- evaluate_run / analyze_group
def _fake_run(ap: list[float], entropy: list[float]) -> dict:
    return {"history_ap": ap, "history_entropy": entropy, "history_entropy_score": entropy}


def test_evaluate_run_delta_non_negativo_su_best():
    ap = [0.1, 0.3, 0.5, 0.4, 0.35, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3]
    entropy = list(np.linspace(10.0, 2.0, len(ap)))
    rows = evaluate_run(_fake_run(ap, entropy), "history_entropy")
    assert len(rows) == 16  # griglia 4x4 completa (k=18 < len(entropy)=19)
    for row in rows:
        assert row["delta"] >= -1e-12  # best_ap e' il massimo, mai battuto


def test_analyze_group_curva_troppo_corta_nessun_crash():
    # curva piu' corta del piu' piccolo k di K_GRID (5): nessuna config valutabile, mai nel
    # pilota/sweep reali (60-100 epoche) ma capita negli smoke a poche epoche
    ap = [0.1, 0.2, 0.3]
    entropy = [10.0, 8.0, 6.0]
    result = analyze_group([_fake_run(ap, entropy)])
    assert result["history_entropy"]["best_config"] is None
    assert np.isnan(result["history_entropy"]["best_config_median_delta"])


def _fake_run_seed(seed, ap, entropy):
    return {"seed": seed, "history_ap": ap, "history_entropy": entropy,
            "history_entropy_score": entropy}


def test_pick_verification_target_coerente_con_entropystop_select():
    ap = list(np.linspace(0.1, 0.6, 20))
    entropy = list(np.linspace(10.0, 1.0, 20))  # scende monotona, buona correlazione
    runs = [_fake_run_seed(42, ap, entropy), _fake_run_seed(99, ap, entropy)]
    stop_ep, recorded_ap, bc = pick_verification_target(runs, seed=42)
    bc_expected = analyze_group(runs)["history_entropy_score"]["best_config"]
    expected_stop = entropystop_select(entropy, bc_expected["k"], bc_expected["r_down"])
    assert stop_ep == expected_stop
    assert recorded_ap == ap[expected_stop]
    assert bc == {"k": bc_expected["k"], "r_down": bc_expected["r_down"]}


def test_pick_verification_target_seed_assente_solleva_valueerror():
    runs = [_fake_run_seed(42, [0.1, 0.2], [5.0, 4.0])]
    with pytest.raises(ValueError):
        pick_verification_target(runs, seed=999)


def test_pick_verification_target_curva_corta_usa_fallback_senza_crash():
    # troppo corta per K_GRID (best_config None): fallback k=3,r_down=0.05, come cmd_plot
    ap = [0.1, 0.2, 0.3]
    entropy = [10.0, 8.0, 6.0]
    runs = [_fake_run_seed(42, ap, entropy)]
    stop_ep, recorded_ap, bc = pick_verification_target(runs, seed=42)
    assert bc == {"k": 3, "r_down": 0.05}
    assert recorded_ap == ap[stop_ep]


def test_analyze_group_due_varianti_presenti():
    ap = list(np.linspace(0.1, 0.6, 20))
    entropy_good = list(np.linspace(10.0, 1.0, 20))  # correla bene (decrescente mentre ap cresce)
    runs = [{"history_ap": ap, "history_entropy": entropy_good,
            "history_entropy_score": list(np.random.default_rng(i).uniform(0, 1, 20))}
           for i in range(3)]
    result = analyze_group(runs)
    assert set(result.keys()) == {"history_entropy", "history_entropy_score"}
    assert result["history_entropy"]["n_seeds"] == 3
    # curva perfettamente anticorrelata -> Pearson molto negativo su tutti i semi
    assert result["history_entropy"]["n_seeds_pearson_lt_neg05"] == 3


# ---------------------------------------------------------------- decide_pilot
def _group_result(pearson_median: float, n_lt_neg05: int, tv_median: float, delta: float,
                  n_seeds: int = 2) -> dict:
    row = {"n_seeds": n_seeds, "best_config": {"k": 10, "r_down": 0.05},
          "best_config_median_delta": delta, "pearson_per_seed": [pearson_median] * n_seeds,
          "pearson_median": pearson_median, "n_seeds_pearson_lt_neg05": n_lt_neg05,
          "tv_over_range_per_seed": [tv_median] * n_seeds, "tv_over_range_median": tv_median,
          "cap_fixed_median_delta": delta * 2, "all_configs_median": {}}
    return {"history_entropy": row, "history_entropy_score": row}


def test_decide_pilot_un_solo_lr_passa_pulito():
    groups = {0.002071: _group_result(pearson_median=-0.2, n_lt_neg05=0, tv_median=12.0, delta=0.05),
             0.0002: _group_result(pearson_median=-0.7, n_lt_neg05=2, tv_median=3.0, delta=0.02)}
    v = decide_pilot(groups)
    assert v["verdict"] == "GO"
    assert v["winner_lr"] == 0.0002


def test_decide_pilot_entrambi_passano_vince_delta_minore():
    groups = {0.002071: _group_result(pearson_median=-0.6, n_lt_neg05=2, tv_median=2.0, delta=0.08),
             0.0002: _group_result(pearson_median=-0.7, n_lt_neg05=2, tv_median=3.0, delta=0.02)}
    v = decide_pilot(groups)
    assert v["verdict"] == "GO"
    assert v["winner_lr"] == 0.0002  # Delta assoluto minore (0.02 < 0.08)


def test_decide_pilot_nessuno_passa_stop():
    groups = {0.002071: _group_result(pearson_median=0.1, n_lt_neg05=0, tv_median=14.0, delta=0.09),
             0.0002: _group_result(pearson_median=-0.1, n_lt_neg05=0, tv_median=6.0, delta=0.07)}
    v = decide_pilot(groups)
    assert v["verdict"] == "STOP"
    assert v["winner_lr"] is None


def test_decide_pilot_un_solo_lr_pearson_ma_non_tv():
    # un solo lr ha Pearson<-0.5 ma la curva non e' liscia (TV/range>=5): vince comunque
    groups = {0.002071: _group_result(pearson_median=-0.6, n_lt_neg05=1, tv_median=9.0, delta=0.06),
             0.0002: _group_result(pearson_median=0.0, n_lt_neg05=0, tv_median=2.0, delta=0.5)}
    v = decide_pilot(groups)
    assert v["verdict"] == "GO"
    assert v["winner_lr"] == 0.002071


def test_decide_pilot_numero_gruppi_errato_solleva():
    with pytest.raises(ValueError):
        decide_pilot({0.1: _group_result(-0.6, 1, 2.0, 0.05)})


# -------------------------------------------------------------------- _MmapView
def test_mmapview_len_corretto():
    arr = np.arange(1000, dtype=np.float32).reshape(100, 10)
    idx = np.array([5, 10, 50, 99])
    v = _MmapView(arr, idx)
    assert len(v) == 4


def test_mmapview_getitem_restituisce_contiguo_float32():
    arr = np.arange(2000, dtype=np.float32).reshape(200, 10)
    idx = np.array([0, 50, 100, 150])
    v = _MmapView(arr, idx)
    chunk = v[0:2]
    assert chunk.dtype == np.float32
    assert chunk.flags.c_contiguous
    assert chunk.shape == (2, 10)


def test_mmapview_getitem_dati_corretti():
    arr = np.arange(1000, dtype=np.float32).reshape(100, 10)
    idx = np.array([3, 17, 42, 99])
    v = _MmapView(arr, idx)
    # slice [1:3] -> indici [17, 42]
    chunk = v[1:3]
    np.testing.assert_array_equal(chunk[0], arr[17])
    np.testing.assert_array_equal(chunk[1], arr[42])


def test_mmapview_getitem_slice_vuota():
    arr = np.arange(100, dtype=np.float32).reshape(10, 10)
    idx = np.array([0, 1, 2])
    v = _MmapView(arr, idx)
    chunk = v[1:1]
    assert len(chunk) == 0


def test_mmapview_getitem_tutto_l_array():
    arr = np.arange(500, dtype=np.float32).reshape(50, 10)
    idx = np.array([10, 20, 30, 40])
    v = _MmapView(arr, idx)
    chunk = v[:]
    assert chunk.shape == (4, 10)
    for i, original_idx in enumerate(idx):
        np.testing.assert_array_equal(chunk[i], arr[original_idx])


def test_mmapview_equivalenza_con_ascontiguousarray():
    """Il risultato di _MmapView[:] deve essere identico a
    np.ascontiguousarray(arr[idx], dtype=float32)."""
    rng = np.random.default_rng(42)
    arr = rng.standard_normal((500, 91), dtype=np.float32) if hasattr(rng, 'standard_normal') else rng.randn(500, 91).astype(np.float32)
    idx = np.sort(rng.choice(500, size=100, replace=False))
    v = _MmapView(arr, idx)
    # ricostruzione chunk per chunk (come farebbe compute_scores_chunked)
    chunk_size = 30
    rebuilt = np.concatenate([v[i:i+chunk_size] for i in range(0, len(v), chunk_size)])
    # riferimento: copia contigua completa
    ref = np.ascontiguousarray(arr[idx], dtype=np.float32)
    np.testing.assert_array_equal(rebuilt, ref)


def test_mmapview_chunk_size_minore_di_un_blocco():
    """compute_scores_chunked usa chunk_size=50000: verifica che chunk piccoli
    ricostruiscono comunque l'array completo."""
    arr = np.arange(1000, dtype=np.float32).reshape(100, 10)
    idx = np.sort(np.random.default_rng(7).choice(100, size=37, replace=False))
    v = _MmapView(arr, idx)
    parts = [v[i:i+7] for i in range(0, len(v), 7)]
    rebuilt = np.concatenate(parts)
    ref = np.ascontiguousarray(arr[idx], dtype=np.float32)
    np.testing.assert_array_equal(rebuilt, ref)


@settings(max_examples=100, deadline=None)
@given(
    st.integers(min_value=10, max_value=500),
    st.integers(min_value=1, max_value=20),
    st.integers(min_value=1, max_value=50),
    st.integers(min_value=1, max_value=1000),
)
def test_fuzz_mmapview_chunking_preserva_dati(n_rows, n_cols, n_idx, chunk_size):
    """Fuzz: per ogni combinazione di parametri, la ricostruzione chunk-per-chunk
    di _MmapView deve essere identica alla copia contigua completa."""
    rng = np.random.default_rng(n_rows * 1000 + n_idx)
    arr = rng.standard_normal((n_rows, n_cols)).astype(np.float32)
    n_idx = min(n_idx, n_rows)
    idx = np.sort(rng.choice(n_rows, size=n_idx, replace=False))
    v = _MmapView(arr, idx)
    parts = [v[i:i+chunk_size] for i in range(0, len(v), chunk_size)]
    rebuilt = np.concatenate(parts)
    ref = np.ascontiguousarray(arr[idx], dtype=np.float32)
    np.testing.assert_array_equal(rebuilt, ref)
    assert rebuilt.dtype == np.float32
    assert rebuilt.flags.c_contiguous


def test_mmapview_indici_non_ordinati_funziona_comunque():
    """Anche se progettato per indici ordinati, _MmapView deve funzionare
    anche con indici non ordinati (robustezza)."""
    arr = np.arange(100, dtype=np.float32).reshape(10, 10)
    idx = np.array([7, 2, 5, 1])
    v = _MmapView(arr, idx)
    chunk = v[:]
    np.testing.assert_array_equal(chunk[0], arr[7])
    np.testing.assert_array_equal(chunk[1], arr[2])


def test_mmapview_zero_memory_nessun_accesso():
    """_MmapView non accede al mmap fino a __getitem__. Verificabile creando
    un mmap che solleverebbe errore se accesso."""
    class _ExplodingMmap:
        def __getitem__(self, key):
            raise RuntimeError("accesso non autorizzato")
    idx = np.array([0, 1, 2])
    v = _MmapView(_ExplodingMmap(), idx)
    # nessuna eccezione fin qui: il mmap non è stato toccato
    assert len(v) == 3


# ---------------------------------------------------------------- save/load pesi npz (A1)
def test_save_load_weights_roundtrip(tmp_path):
    """save_weights_npz/load_weights_npz ricostruiscono la lista di pesi identica
    (per model.set_weights) — NumPy-puro, nessun TF."""
    rng = np.random.default_rng(0)
    ws = [rng.standard_normal((3, 4)).astype(np.float32),
          np.zeros(4, np.float32),
          np.arange(6, dtype=np.float32).reshape(2, 3)]
    p = tmp_path / "weights_epoch_007.npz"
    save_weights_npz(ws, p)
    assert p.exists()
    back = load_weights_npz(p)
    assert len(back) == len(ws)
    for a, b in zip(ws, back):
        assert a.shape == b.shape
        np.testing.assert_array_equal(a, b)


def test_save_load_weights_ordine_preservato_oltre_dieci(tmp_path):
    """Con >10 array l'ordine deve restare w0..w11 (accesso per chiave esplicita,
    non ordinamento lessicografico che metterebbe w10 dopo w1)."""
    ws = [np.full((2,), float(i), np.float32) for i in range(12)]
    p = tmp_path / "w.npz"
    save_weights_npz(ws, p)
    back = load_weights_npz(p)
    assert len(back) == 12
    for i, b in enumerate(back):
        assert np.all(b == float(i)), f"posizione {i} fuori ordine"


# ---------------------------------------------------------------- discover_grid_cells (A2)
def _touch_json(base, rate_dir, lr_dir, seed):
    d = base / rate_dir / lr_dir
    d.mkdir(parents=True, exist_ok=True)
    (d / f"seed_{seed}.json").write_text("{}")


def test_discover_grid_cells_chiave_per_stringa_niente_collisione(tmp_path):
    """lr_0.0002 (pilota) e lr_2e-4 (grid) hanno lo STESSO float ma restano celle
    distinte perche' la chiave e' la stringa di directory, non float(lr)."""
    _touch_json(tmp_path, "rate_0.01", "lr_2e-4", 42)
    _touch_json(tmp_path, "rate_0.01", "lr_0.0002", 99)
    cells = discover_grid_cells(tmp_path)
    assert ("rate_0.01", "lr_2e-4") in cells
    assert ("rate_0.01", "lr_0.0002") in cells
    assert len(cells) == 2  # NON fuse


def test_discover_grid_cells_esclusione(tmp_path):
    """exclude_lr_dirs esclude le dir pilota workstation dagli aggregati della griglia VPS."""
    _touch_json(tmp_path, "rate_0.01", "lr_2e-4", 42)
    _touch_json(tmp_path, "rate_0.01", "lr_0.0002", 99)
    _touch_json(tmp_path, "rate_0.01", "lr_0.002071", 99)
    cells = discover_grid_cells(tmp_path, exclude_lr_dirs=("lr_0.0002", "lr_0.002071"))
    assert set(cells) == {("rate_0.01", "lr_2e-4")}


def test_discover_grid_cells_raccoglie_tutti_i_semi(tmp_path):
    for s in (42, 99, 2024, 2034):
        _touch_json(tmp_path, "rate_0.005", "lr_1e-3", s)
    cells = discover_grid_cells(tmp_path)
    assert len(cells[("rate_0.005", "lr_1e-3")]) == 4


# ---------------------------------------------------------------- load_runs / discover_groups (bug P1)
def test_load_runs_stringa_esatta_non_float_riformattato(tmp_path):
    """float("1e-3") si riformatta come "0.001", NON "1e-3": load_runs deve usare la stringa
    cosi' com'e', mai passarla per un giro float() (altrimenti il pattern non trova la dir reale)."""
    d = tmp_path / "rate_0.005" / "lr_1e-3"
    d.mkdir(parents=True)
    (d / "seed_42.json").write_text(json.dumps({"marker": "nodo"}))
    runs = load_runs(tmp_path, "0.005", "1e-3")
    assert len(runs) == 1
    assert runs[0]["marker"] == "nodo"


def test_load_runs_5e5_niente_zero_iniziale(tmp_path):
    """float(5e-05) si riformatta come "5e-05" (zero iniziale), diverso da "lr_5e-5" reale."""
    d = tmp_path / "rate_0.001" / "lr_5e-5"
    d.mkdir(parents=True)
    (d / "seed_42.json").write_text(json.dumps({"marker": "ok"}))
    runs = load_runs(tmp_path, "0.001", "5e-5")
    assert len(runs) == 1


def test_load_runs_distingue_pilota_da_griglia_stesso_float(tmp_path):
    """lr_2.071e-3 (griglia VPS) e lr_0.002071 (pilota workstation) sono lo STESSO float ma directory
    diverse: load_runs deve leggere quella richiesta, mai l'altra per collisione numerica."""
    d_vps = tmp_path / "rate_0.01" / "lr_2.071e-3"
    d_vps.mkdir(parents=True)
    (d_vps / "seed_42.json").write_text(json.dumps({"marker": "nodo"}))
    d_pilota = tmp_path / "rate_0.01" / "lr_0.002071"
    d_pilota.mkdir(parents=True)
    (d_pilota / "seed_42.json").write_text(json.dumps({"marker": "pilota"}))

    runs_vps = load_runs(tmp_path, "0.01", "2.071e-3")
    assert [r["marker"] for r in runs_vps] == ["nodo"]
    runs_pilota = load_runs(tmp_path, "0.01", "0.002071")
    assert [r["marker"] for r in runs_pilota] == ["pilota"]


def test_discover_groups_ritorna_stringhe_esatte(tmp_path):
    _touch_json(tmp_path, "rate_0.005", "lr_5e-5", 42)
    groups = discover_groups(tmp_path)
    assert groups == [("0.005", "5e-5")]


def test_discover_groups_pilota_e_griglia_restano_gruppi_distinti(tmp_path):
    _touch_json(tmp_path, "rate_0.01", "lr_2.071e-3", 42)
    _touch_json(tmp_path, "rate_0.01", "lr_0.002071", 99)
    groups = discover_groups(tmp_path)
    assert set(groups) == {("0.01", "2.071e-3"), ("0.01", "0.002071")}


def test_discover_groups_ordine_numerico_non_lessicografico(tmp_path):
    """"1e-3" < "1e-4" per stringa ma 1e-3 > 1e-4 per valore: l'ordine deve essere numerico."""
    _touch_json(tmp_path, "rate_0.005", "lr_1e-3", 42)
    _touch_json(tmp_path, "rate_0.005", "lr_1e-4", 42)
    _touch_json(tmp_path, "rate_0.005", "lr_5e-5", 42)
    groups = discover_groups(tmp_path)
    assert groups == [("0.005", "5e-5"), ("0.005", "1e-4"), ("0.005", "1e-3")]
