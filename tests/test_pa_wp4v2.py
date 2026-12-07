"""Test WP-4_v2 — criterio d'arresto label-free del PA (pseudo di monitoring calibrate).

Copre le sole funzioni PURE riusate da tools/pa_wp4v2_repass.py e tools/pa_wp4v2_search.py:
partizione gradiente/monitor_v2 leak-free (lib.secondo_stadio.data.partition_gradient_monitor),
I/O pesi per-epoca e forward NumPy-puro (lib.secondo_stadio.mlp_numpy), BCE e Pearson NaN-safe
(lib.secondo_stadio.metrics), seed deterministico delle pseudo-monitor per trial
(lib.secondo_stadio.generators.pseudo_seed_for_trial), e il diagnostico locale di
tools/pa_wp4v2_search.py (pattern repo: sys.path.insert(tools) + import diretto, come
tests/test_dae_entropy_contam.py). Nessun training: i driver (pa_wp4v2_repass.py, i sottocomandi
di pa_wp4v2_search.py) restano non testati direttamente (mirror di pa_es_history.py, mai testato
per import — solo le sue dipendenze pure lo sono, stesso principio qui).

Test BLOCCANTE: test_mlp_forward_matches_tf_build_mlp. Tutta la Fase 2 di WP-4_v2 gira su
mlp_forward (NumPy-puro, mai TF, per costo/thread-safety nel loop Optuna a 16 processi). Se
questa equivalenza non regge entro tolleranza, ogni Pearson calcolato in Fase 2 e' invalido.

Test BLOCCANTE: test_bce_curve_alignment_uses_epoch_plus_one. Bug di allineamento trovato e
corretto il 2026-07-10 (revisione utente): history_ap[i] (JSON Fase 0) e' il valore DOPO l'epoca
i+1, ma la traiettoria pesi e' indicizzata 0..100 (0=stato PRE-training). L'obiettivo originale
confrontava bce_curve[e] calcolata su weights_epoch_{e} con ap_curve[e] SENZA lo scarto di 1 —
sfasamento sistematico su tutta la curva a 100 punti, su tutti i 2000 trial previsti.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lib.secondo_stadio import constants as C
from lib.secondo_stadio.data import load_phi_cache, partition_gradient_monitor
from lib.secondo_stadio.generators import pseudo_seed_for_trial
from lib.secondo_stadio.metrics import bce, pearson_or_worst
from lib.secondo_stadio.mlp_numpy import (consolidate_weight_trajectory,
                                          load_consolidated_trajectory, load_weights_npz,
                                          mlp_forward, save_weights_npz, weights_at_epoch)
from lib.secondo_stadio.model import build_mlp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
_TOOL = Path(__file__).resolve().parent.parent / "tools" / "pa_wp4v2_search.py"
if not _TOOL.exists():
    pytest.skip(f"fuori dal perimetro pubblicato: {_TOOL.name}", allow_module_level=True)

from pa_wp4v2_search import (_bce_curve_fast, _bce_curve_for_pseudo,  # noqa: E402
                             _realistic_es_min_censored, precompute_bce_ben)


# ==================================================================== partition_gradient_monitor

def test_partition_disjoint_and_exhaustive():
    ben_train = np.arange(1000, 2000)  # 1000 posizioni ASSOLUTE (offset, non da 0)
    gradient, monitor = partition_gradient_monitor(ben_train, mon_n=200, seed=42)
    assert len(monitor) == 200
    assert len(gradient) == 800
    assert set(gradient.tolist()).isdisjoint(set(monitor.tolist()))
    assert set(gradient.tolist()) | set(monitor.tolist()) == set(ben_train.tolist())


def test_partition_deterministic_same_seed():
    ben_train = np.arange(5000)
    g1, m1 = partition_gradient_monitor(ben_train, 300, seed=7)
    g2, m2 = partition_gradient_monitor(ben_train, 300, seed=7)
    np.testing.assert_array_equal(g1, g2)
    np.testing.assert_array_equal(m1, m2)


def test_partition_different_seed_differs():
    ben_train = np.arange(5000)
    _, m1 = partition_gradient_monitor(ben_train, 300, seed=1)
    _, m2 = partition_gradient_monitor(ben_train, 300, seed=2)
    assert not np.array_equal(m1, m2)


def test_partition_mon_n_too_large_raises():
    ben_train = np.arange(50)
    with pytest.raises(ValueError):
        partition_gradient_monitor(ben_train, mon_n=100, seed=0)


@settings(max_examples=40, deadline=None)
@given(st.integers(min_value=10, max_value=2000), st.integers(min_value=0, max_value=1000))
def test_fuzz_partition_disjoint(n_train, seed):
    mon_n = n_train // 3
    if mon_n < 1 or mon_n >= n_train:
        return
    ben_train = np.arange(100_000, 100_000 + n_train)  # offset: verifica indici ASSOLUTI, non [0,n)
    gradient, monitor = partition_gradient_monitor(ben_train, mon_n, seed)
    g_set, m_set = set(gradient.tolist()), set(monitor.tolist())
    assert g_set.isdisjoint(m_set)
    assert len(m_set) == mon_n
    assert g_set | m_set == set(ben_train.tolist())


def test_partition_three_way_with_select_leak_free(phi_cache_dir):
    """Contratto end-to-end di WP-4_v2 (mirror di pa_wp4v2_repass.py): gradient_v2/monitor_v2/
    select disgiunti a tre vie, sulla stessa cache phi sintetica di tests/test_s2_data.py
    (300 righe val, es_n_attacks=0 -> att_es = TUTTI gli attacchi, stessa convenzione dei driver)."""
    sh = load_phi_cache(phi_cache_dir, phi_cache_dir / "val_Attack.npy",
                        val_frac=C.VAL_FRAC, split_seed=C.SPLIT_SEED, es_n_attacks=0)
    ben_train = sh["ben_pos"][sh["idx_train"]]
    ben_select = sh["ben_pos"][sh["idx_select"]]
    assert set(sh["att_es"].tolist()) == set(sh["att_pos"].tolist())  # es_n_attacks=0 -> pool intero

    mon_n = max(1, len(ben_train) // 4)  # cache sintetica piccola: mon_n scalato, mai la costante reale
    gradient, monitor = partition_gradient_monitor(ben_train, mon_n, seed=999)
    g_set, m_set, s_set = (set(gradient.tolist()), set(monitor.tolist()), set(ben_select.tolist()))
    assert g_set.isdisjoint(m_set)
    assert g_set.isdisjoint(s_set)
    assert m_set.isdisjoint(s_set)
    assert len(gradient) + len(monitor) + len(ben_select) == len(sh["ben_pos"])


# ==================================================================== bce

def test_bce_known_case():
    y = np.array([0.0, 1.0])
    p = np.array([0.5, 0.5])
    assert bce(y, p) == pytest.approx(np.log(2.0), rel=1e-6)


def test_bce_near_perfect_prediction_close_to_zero():
    y = np.array([0.0, 1.0, 0.0, 1.0])
    p = np.array([1e-6, 1 - 1e-6, 1e-6, 1 - 1e-6])
    assert 0.0 <= bce(y, p) < 1e-4


def test_bce_clips_extreme_p_no_nan_inf():
    y = np.array([0.0, 1.0])
    p = np.array([0.0, 1.0])  # esatti a 0/1: senza clip, log(0) = -inf
    val = bce(y, p)
    assert np.isfinite(val)
    assert val >= 0.0


# ==================================================================== pearson_or_worst

def test_pearson_or_worst_perfect_anticorrelation():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    assert pearson_or_worst(a, b) == pytest.approx(-1.0, abs=1e-9)


def test_pearson_or_worst_degenerate_constant_curve_returns_worst():
    a = np.array([1.0, 1.0, 1.0, 1.0])  # varianza nulla
    b = np.array([1.0, 2.0, 3.0, 4.0])
    assert pearson_or_worst(a, b) == 1.0


def test_pearson_or_worst_too_few_finite_points_returns_worst():
    a = np.array([1.0, np.nan, np.nan, np.nan])
    b = np.array([1.0, 2.0, 3.0, 4.0])
    assert pearson_or_worst(a, b) == 1.0


def test_pearson_or_worst_custom_worst_value():
    a = np.array([1.0, 1.0])
    b = np.array([1.0, 2.0])
    assert pearson_or_worst(a, b, worst=99.0) == 99.0


# ==================================================================== pseudo_seed_for_trial

def test_pseudo_seed_deterministic():
    assert pseudo_seed_for_trial(17, 20260711) == pseudo_seed_for_trial(17, 20260711)


def test_pseudo_seed_varies_with_trial_number():
    seeds = {pseudo_seed_for_trial(n, 20260711) for n in range(50)}
    assert len(seeds) == 50  # nessuna collisione sui primi 50 trial


def test_pseudo_seed_varies_with_base():
    assert pseudo_seed_for_trial(0, 1) != pseudo_seed_for_trial(0, 2)


def test_pseudo_seed_feeds_valid_rng():
    seed = pseudo_seed_for_trial(3, C.PSEUDO_MONITOR_SEED)
    rng = np.random.default_rng(seed)  # non deve sollevare: range valido per default_rng
    assert 0 <= seed < 2**31
    assert np.isfinite(rng.normal())


# ==================================================================== save/load_weights_npz

def _fake_weights(n_arrays=13, seed=0):
    """Lista di array eterogenei (>=10, per stressare l'ordinamento w2/w10)."""
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(3, i + 1)).astype(np.float32) for i in range(n_arrays)]


def test_weights_npz_roundtrip(tmp_path):
    weights = _fake_weights()
    path = tmp_path / "w.npz"
    save_weights_npz(weights, path)
    loaded = load_weights_npz(path)
    assert len(loaded) == len(weights)
    for orig, back in zip(weights, loaded):
        np.testing.assert_array_equal(orig, back)


def test_weights_npz_roundtrip_order_numeric_not_lexicographic(tmp_path):
    # con >=10 array, un ordinamento lessicografico sul nome ("w10" < "w2") romperebbe l'ordine
    weights = _fake_weights(n_arrays=12)
    path = tmp_path / "w.npz"
    save_weights_npz(weights, path)
    loaded = load_weights_npz(path)
    for i, (orig, back) in enumerate(zip(weights, loaded)):
        assert orig.shape == back.shape, f"array {i}: ordine alterato"
        np.testing.assert_array_equal(orig, back)


# ==================================================================== consolidate/load trajectory

def test_consolidate_and_load_trajectory_roundtrip(tmp_path):
    weights_dir = tmp_path / "weights_seed_0"
    weights_dir.mkdir()
    n_epochs = 4
    trajectory = [_fake_weights(n_arrays=6, seed=e) for e in range(n_epochs + 1)]
    for e, w in enumerate(trajectory):
        save_weights_npz(w, weights_dir / f"weights_epoch_{e:03d}.npz")

    out_dir = tmp_path / "consolidated"
    n_pairs = consolidate_weight_trajectory(weights_dir, out_dir, n_epochs)
    assert n_pairs == 3  # 6 array / 2 = 3 Dense (kernel+bias)

    traj = load_consolidated_trajectory(out_dir, mmap=True)
    assert len(traj) == 6
    for e in range(n_epochs + 1):
        w_e = weights_at_epoch(traj, e)
        for orig, back in zip(trajectory[e], w_e):
            np.testing.assert_array_equal(orig, back)


def test_consolidated_trajectory_memmap_multiple_independent_opens(tmp_path):
    """Segnalazione utente: np.memmap(mode='r') letto da piu' processi/handle concorrenti e'
    safe. Qui si simula con due handle indipendenti sullo stesso file consolidato (stesso
    pattern di accesso dei 16 worker Optuna, ciascuno con la propria load_consolidated_trajectory)."""
    weights_dir = tmp_path / "weights_seed_0"
    weights_dir.mkdir()
    trajectory = [_fake_weights(n_arrays=4, seed=e) for e in range(3)]
    for e, w in enumerate(trajectory):
        save_weights_npz(w, weights_dir / f"weights_epoch_{e:03d}.npz")
    out_dir = tmp_path / "consolidated"
    consolidate_weight_trajectory(weights_dir, out_dir, n_epochs=2)

    traj_a = load_consolidated_trajectory(out_dir, mmap=True)
    traj_b = load_consolidated_trajectory(out_dir, mmap=True)  # secondo handle indipendente
    for wa, wb in zip(traj_a, traj_b):
        assert isinstance(wa, np.memmap)
        np.testing.assert_array_equal(np.asarray(wa), np.asarray(wb))


# ==================================================================== mlp_forward vs TF (BLOCCANTE)

@pytest.mark.parametrize("n_layers,ratio,dropout", [
    (2, 0.6159888054811458, 0.0),      # architettura #589 (dropout=0, confronto pulito)
    (2, 0.6159888054811458, 0.2748),   # con dropout attivo: deve restare no-op a training=False
    (3, 0.5, 0.1),
])
def test_mlp_forward_matches_tf_build_mlp(n_layers, ratio, dropout):
    """Test BLOCCANTE (piano WP-4_v2, segnalazione utente): tutta la Fase 2 gira su mlp_forward
    NumPy-puro, mai su TF. Se questa equivalenza non regge entro tolleranza, ogni Pearson
    calcolato in Fase 2 e' invalido — deve fallire la suite, non solo avvisare."""
    params = {"h1": 64, "n_layers": n_layers, "ratio": ratio, "dropout": dropout,
              "l2_reg": C.L2_FIXED_S2}
    model = build_mlp(params)
    weights = model.get_weights()

    rng = np.random.default_rng(123)
    X = rng.normal(size=(200, C.PHI_DIM)).astype(np.float32)

    tf_out = model.predict(X, batch_size=64, verbose=0).ravel()
    np_out = mlp_forward(weights, X)

    assert np_out.shape == tf_out.shape
    assert np_out.dtype == np.float32
    np.testing.assert_allclose(np_out, tf_out, atol=1e-5, rtol=0)


def test_mlp_forward_output_in_unit_interval():
    params = {"h1": 32, "n_layers": 2, "ratio": 0.5, "dropout": 0.0, "l2_reg": 0.0}
    model = build_mlp(params)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, C.PHI_DIM)).astype(np.float32)
    out = mlp_forward(model.get_weights(), X)
    assert out.shape == (50,)
    assert np.all((out >= 0.0) & (out <= 1.0))


def test_mlp_forward_rejects_odd_weights_list():
    with pytest.raises(ValueError):
        mlp_forward([np.zeros((3, 3), np.float32)], np.zeros((2, 3), np.float32))


# ==================================================================== _realistic_es_min_censored
# (tools/pa_wp4v2_search.py — diagnostico locale, pattern repo: sys.path.insert(tools) + import)

def test_realistic_es_min_censored_triggers_patience():
    # scende fino a ep2, poi piatta per >= patience epoche -> la patience scatta
    curve = [1.0, 0.5, 0.2, 0.2, 0.2, 0.2, 0.2]
    ep, scattato = _realistic_es_min_censored(curve, patience=3)
    assert ep == 2
    assert scattato is True


def test_realistic_es_min_censored_censored_if_still_improving():
    curve = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]  # monotona decrescente fino al cap: mai stop
    ep, scattato = _realistic_es_min_censored(curve, patience=3)
    assert ep == 5  # ultimo, sempre migliorativo -> stop CENSURATO
    assert scattato is False


# ==================================================================== allineamento epoche (BLOCCANTE)
# Bug trovato e corretto 2026-07-10: history_ap[i] (quindi bce_curve[i]) e' il valore DOPO
# l'epoca i+1, ma weights_at_epoch(traj, idx)/benign_scores[idx] sono indicizzati 0..100 (0 =
# stato PRE-training). Il codice originale usava idx=e invece di idx=e+1: sfasamento di un'epoca
# su tutta la curva. _bce_curve_for_pseudo e' l'unico punto che fa questo accesso (usato sia
# dall'obiettivo di Fase 2 sia da cmd_validate di Fase 3): testarlo copre entrambi i chiamanti.

def test_bce_curve_alignment_uses_epoch_plus_one(tmp_path):
    """Traiettoria a 1 layer (W=0, bias=indice-epoca) -> il forward produce sigmoid(bias),
    un valore COSTANTE e univoco per ogni epoca (sigmoid e' strettamente crescente, nessuna
    collisione fra 0..n_epochs). bce_curve[e] deve usare i pesi dell'epoca e+1 (sigmoid(e+1)),
    non quelli dell'epoca e (sigmoid(e), il vecchio bug) — il test fallisce se l'indicizzazione
    torna a essere quella sbagliata."""
    n_epochs = 5
    weights_dir = tmp_path / "weights_seed_0"
    weights_dir.mkdir()
    for e in range(n_epochs + 1):
        W = np.array([[0.0]], dtype=np.float32)   # 1x1, azzera sempre l'input
        b = np.array([float(e)], dtype=np.float32)  # bias = indice epoca, univoco
        save_weights_npz([W, b], weights_dir / f"weights_epoch_{e:03d}.npz")
    out_dir = tmp_path / "consolidated"
    consolidate_weight_trajectory(weights_dir, out_dir, n_epochs)
    traj = load_consolidated_trajectory(out_dir, mmap=True)

    X = np.zeros((1, 1), dtype=np.float32)  # input irrilevante (W=0 lo annulla sempre)
    pseudo_phi = X
    # bscores: STESSA convenzione di produzione di cmd_precalc (mappa 1:1 diretta, indice e <->
    # weights_epoch_{e}), shape (n_epochs+1, 1).
    bscores = np.stack([mlp_forward(weights_at_epoch(traj, e), X) for e in range(n_epochs + 1)])
    y_mon = np.array([0.0, 1.0])  # 1 benigno + 1 pseudo

    bce_curve = _bce_curve_for_pseudo(pseudo_phi, y_mon, traj, bscores, n_epochs)

    for i in range(n_epochs):
        correct_score = 1.0 / (1.0 + np.exp(-(i + 1)))  # sigmoid(i+1) = epoca CORRETTA (i+1)
        wrong_score = 1.0 / (1.0 + np.exp(-i))           # sigmoid(i) = epoca SBAGLIATA (vecchio bug)
        expected_bce = bce(y_mon, np.array([correct_score, correct_score]))
        wrong_bce = bce(y_mon, np.array([wrong_score, wrong_score]))
        # tolleranza 1e-3: mlp_forward calcola in float32 (v. lib.secondo_stadio.mlp_numpy), il
        # valore "atteso" qui e' float64 -> ai bias piu' alti (sigmoid vicino a 1, BCE amplifica
        # l'errore relativo via log(1-p)) lo scarto di precisione arriva a ~1e-6 — non un bug di
        # allineamento (il check "wrong" sotto verifica lo scarto REALE fra epoche adiacenti,
        # ordine 1e-2 o piu', ampiamente distinguibile dal rumore float32).
        assert abs(bce_curve[i] - expected_bce) < 1e-3, \
            f"epoca {i}: bce_curve non usa i pesi dell'epoca {i + 1} (allineamento rotto)"
        assert abs(bce_curve[i] - wrong_bce) > 1e-2, \
            f"epoca {i}: bce_curve coincide col vecchio bug (pesi dell'epoca {i}, non {i + 1})"


def test_bce_curve_alignment_raises_on_length_mismatch():
    """L'assert difensivo in _bce_curve_for_pseudo deve rifiutare esplicitamente una traiettoria
    pesi/precalc la cui lunghezza non e' n_e+1 (sintomo di partizione/precalc incoerenti)."""
    class _FakeTraj:
        def __getitem__(self, i):
            return np.zeros((3, 1))  # shape[0] = 3, MA n_e=5 -> attesi 6

    bscores_bad = np.zeros((3, 1))
    with pytest.raises(AssertionError):
        _bce_curve_for_pseudo(np.zeros((1, 1), np.float32), np.array([0.0, 1.0]),
                              _FakeTraj(), bscores_bad, n_e=5)


# ==================================================================== _bce_curve_fast (path Fase 2)
# Ottimizzazione 2026-07-10 (profilo: ~2/3 del tempo del path di riferimento erano allocazioni
# ripetute, non matmul): buffer in-place + BCE benigna precalcolata + break anticipato allo stop.
# _bce_curve_for_pseudo RESTA come riferimento: questi test dimostrano l'equivalenza (curva,
# allineamento e+1, semantica dello stop) — se il path veloce diverge, ogni trial di Fase 2 e'
# invalido, quindi il test di equivalenza e' BLOCCANTE quanto quello di allineamento.

def _random_consolidated_traj(tmp_path, rng, n_epochs, dims=(5, 8, 4, 1)):
    """Traiettoria casuale a 3 Dense (5->8->4->1) nel formato consolidato di produzione."""
    weights_dir = tmp_path / "w"
    weights_dir.mkdir(parents=True)
    for e in range(n_epochs + 1):
        weights = []
        for i in range(len(dims) - 1):
            weights += [rng.standard_normal((dims[i], dims[i + 1])).astype(np.float32),
                        rng.standard_normal(dims[i + 1]).astype(np.float32)]
        save_weights_npz(weights, weights_dir / f"weights_epoch_{e:03d}.npz")
    out_dir = tmp_path / "cons"
    consolidate_weight_trajectory(weights_dir, out_dir, n_epochs)
    return load_consolidated_trajectory(out_dir, mmap=True)


def test_bce_curve_fast_equivale_al_riferimento(tmp_path):
    """Curva piena del path veloce == _bce_curve_for_pseudo a meno della sola associativita'
    float64 della media pesata (il forward e' bit-identico: stessi GEMM, sigmoid con lo stesso
    round-trip float32 di mlp_forward)."""
    rng = np.random.default_rng(0)
    n_epochs, n_b, n_ps = 12, 40, 30
    traj = _random_consolidated_traj(tmp_path, rng, n_epochs)
    X_b = rng.standard_normal((n_b, 5)).astype(np.float32)
    pseudo = rng.standard_normal((n_ps, 5)).astype(np.float32)
    bscores = np.stack([mlp_forward(weights_at_epoch(traj, e), X_b) for e in range(n_epochs + 1)])
    y_mon = np.r_[np.zeros(n_b), np.ones(n_ps)]

    ref = _bce_curve_for_pseudo(pseudo, y_mon, traj, bscores, n_epochs)
    fast, stop_f, sc_f = _bce_curve_fast(pseudo, traj, precompute_bce_ben(bscores),
                                         n_b, n_epochs, patience=None)
    assert fast.shape == ref.shape
    assert np.max(np.abs(fast - ref)) < 1e-10
    # patience=None: stop degradato ad argmin (primo minimo, stessa semantica del tracker), mai scattato
    assert stop_f == int(np.argmin(fast))
    assert sc_f is False


def test_bce_curve_fast_break_coincide_con_es(tmp_path):
    """Proprieta' (BLOCCANTE per il break anticipato): (stop_ep, scattato) col break ==
    _realistic_es_min_censored sulla curva PIENA, per traiettorie casuali e patience diverse;
    e il prefisso ritornato e' un prefisso esatto (array_equal) della curva piena."""
    rng = np.random.default_rng(1)
    for case in range(8):
        n_epochs = int(rng.integers(6, 20))
        traj = _random_consolidated_traj(tmp_path / f"case{case}", rng, n_epochs)
        n_b, n_ps = 20, 15
        X_b = rng.standard_normal((n_b, 5)).astype(np.float32)
        pseudo = rng.standard_normal((n_ps, 5)).astype(np.float32)
        bscores = np.stack([mlp_forward(weights_at_epoch(traj, e), X_b)
                            for e in range(n_epochs + 1)])
        bce_ben = precompute_bce_ben(bscores)
        full, _, _ = _bce_curve_fast(pseudo, traj, bce_ben, n_b, n_epochs, patience=None)
        for patience in (1, 2, 4):
            pref, stop_ep, scattato = _bce_curve_fast(pseudo, traj, bce_ben, n_b, n_epochs,
                                                      patience=patience)
            exp_stop, exp_sc = _realistic_es_min_censored(full, patience)
            assert (stop_ep, scattato) == (exp_stop, exp_sc), \
                f"case {case} patience {patience}: break anticipato != ES sulla curva piena"
            assert np.array_equal(pref, full[:len(pref)]), \
                f"case {case} patience {patience}: il prefisso non coincide con la curva piena"


def test_bce_curve_fast_alignment_epoch_plus_one(tmp_path):
    """Stesso scenario del test di allineamento del riferimento (1 layer, W=0, bias=indice
    epoca), sul path veloce: bce_curve[e] deve usare i pesi dell'epoca e+1."""
    n_epochs = 5
    weights_dir = tmp_path / "weights_seed_0"
    weights_dir.mkdir()
    for e in range(n_epochs + 1):
        save_weights_npz([np.array([[0.0]], dtype=np.float32),
                          np.array([float(e)], dtype=np.float32)],
                         weights_dir / f"weights_epoch_{e:03d}.npz")
    out_dir = tmp_path / "consolidated"
    consolidate_weight_trajectory(weights_dir, out_dir, n_epochs)
    traj = load_consolidated_trajectory(out_dir, mmap=True)

    X = np.zeros((1, 1), dtype=np.float32)
    bscores = np.stack([mlp_forward(weights_at_epoch(traj, e), X) for e in range(n_epochs + 1)])
    y_mon = np.array([0.0, 1.0])
    fast, _, _ = _bce_curve_fast(X, traj, precompute_bce_ben(bscores), 1, n_epochs, patience=None)

    for i in range(n_epochs):
        correct_score = 1.0 / (1.0 + np.exp(-(i + 1)))
        wrong_score = 1.0 / (1.0 + np.exp(-i))
        expected_bce = bce(y_mon, np.array([correct_score, correct_score]))
        wrong_bce = bce(y_mon, np.array([wrong_score, wrong_score]))
        # stesse tolleranze del test di riferimento (v. commento la': rumore float32 ~1e-6,
        # scarto reale fra epoche adiacenti >= 1e-2)
        assert abs(fast[i] - expected_bce) < 1e-3, \
            f"epoca {i}: il path veloce non usa i pesi dell'epoca {i + 1} (allineamento rotto)"
        assert abs(fast[i] - wrong_bce) > 1e-2, \
            f"epoca {i}: il path veloce coincide col vecchio bug (epoca {i}, non {i + 1})"


def test_bce_curve_fast_raises_on_length_mismatch(tmp_path):
    """L'assert difensivo deve rifiutare traiettoria/bce_ben la cui lunghezza non e' n_e+1."""
    rng = np.random.default_rng(2)
    traj = _random_consolidated_traj(tmp_path, rng, n_epochs=2)   # shape[0] = 3
    with pytest.raises(AssertionError):
        _bce_curve_fast(np.zeros((1, 5), np.float32), traj, np.zeros(3), n_b=1, n_e=5)
