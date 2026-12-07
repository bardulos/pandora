"""Regola di fusione canonica v2 R_fus = R_AND u {logit>theta_union} u {s_dae>tau_hi}
(lib/secondo_stadio/fusione.py): logit inversa/clip, AND subset di fused, monotonia in
theta_union e in tau_hi_z, calibrazione leak-free dell'FPR sui select, roundtrip build/apply
(con e senza tau_hi), proprieta' superset (Hypothesis) estesa al terzo ramo.
Port dei casi di repo_v5/tests/test_fusione.py (equivalenza statica del modulo portato, v1);
estesi 2026-07-11 per il refactoring v2 (mandato fusione cap3, GATE 1)."""
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from lib.secondo_stadio import fusione as F


def test_logit_inverse_of_sigmoid():
    assert F.logit(np.array([0.5]))[0] == pytest.approx(0.0)
    x = np.array([-2.0, 0.0, 3.0])
    s = 1.0 / (1.0 + np.exp(-x))
    np.testing.assert_allclose(F.logit(s), x, atol=1e-9)


def test_logit_clips_extremes():
    out = F.logit(np.array([0.0, 1.0]))
    assert np.isfinite(out).all()  # no +-inf grazie al clip


def test_and_subset_of_fused():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(1000, 2))
    tau_z, theta_z, theta_u = 0.0, 0.0, 0.5
    andf = F.and_predict(z, tau_z, theta_z)
    fused = F.fuse_predict(z, tau_z, theta_z, theta_u)          # due rami (v1)
    fused3 = F.fuse_predict(z, tau_z, theta_z, theta_u, 0.3)    # tre rami (v2)
    assert np.all(fused[andf])           # ogni AND-positivo e' fused-positivo
    assert fused.sum() >= andf.sum()     # l'unione non rimuove mai
    assert np.all(fused3[fused])         # il ramo DAE-alto e' ADDITIVO: due-rami subset di tre-rami
    assert fused3.sum() >= fused.sum()


def test_fused_monotone_in_theta_union():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(2000, 2))
    counts = [F.fuse_predict(z, 0.0, 0.5, th).sum() for th in [2.0, 1.0, 0.0, -1.0]]
    assert counts == sorted(counts)      # theta piu' basso -> piu' detection


def test_fused_monotone_in_tau_hi():
    """Stessa proprieta' di monotonia di theta_union, sul terzo ramo (ramo DAE-alto):
    tau_hi_z piu' basso (soglia meno estrema) -> piu' detection, mai meno."""
    rng = np.random.default_rng(6)
    z = rng.normal(size=(2000, 2))
    counts = [F.fuse_predict(z, 0.0, 0.5, float("inf"), th).sum()
              for th in [2.0, 1.0, 0.0, -1.0]]
    assert counts == sorted(counts)


def test_andonly_equals_and():
    """AND puro e' il caso degenere theta_union=tau_hi_z=+inf della regola completa a tre
    rami (v1 non e' un'implementazione a parte: e' un punto dello stesso spazio di v2)."""
    rng = np.random.default_rng(2)
    z = rng.normal(size=(500, 2))
    andf = F.and_predict(z, 0.0, 0.0)
    # default impliciti (nessun terzo/quarto argomento): equivalgono a entrambi i rami spenti.
    np.testing.assert_array_equal(F.fuse_predict(z, 0.0, 0.0), andf)
    # esplicito, sui due assi indipendentemente e insieme.
    np.testing.assert_array_equal(F.fuse_predict(z, 0.0, 0.0, float("inf")), andf)
    np.testing.assert_array_equal(
        F.fuse_predict(z, 0.0, 0.0, float("inf"), float("inf")), andf)


def test_tau_hi_branch_fires_independently_of_and_and_union():
    """Un punto che l'AND e l'union NON segnalano (z0 basso, z1 basso: entrambi spenti) puo'
    comunque essere catturato dal terzo ramo se il suo z0 supera tau_hi_z — e' la "rete di
    sicurezza per stadio" del disegno v2 (journal 2026-07-06)."""
    z = np.array([[5.0, -5.0]])   # z0 altissimo (DAE-alto), z1 bassissimo (logit-basso)
    tau_z, theta_z, theta_union = 10.0, 10.0, float("inf")   # AND e union entrambi irraggiungibili
    assert not F.fuse_predict(z, tau_z, theta_z, theta_union)[0]        # senza terzo ramo: muto
    assert F.fuse_predict(z, tau_z, theta_z, theta_union, 3.0)[0]       # con tau_hi_z=3.0: cattura


def test_calibrate_union_leak_free_fpr_on_select():
    rng = np.random.default_rng(3)
    z_select = rng.normal(size=(20000, 2))
    tau_z = 0.0
    theta_z, _ = F.and_theta_z(z_select, tau_z, 0.005)
    theta_u = F.calibrate_union_theta(z_select, tau_z, theta_z, 0.01)
    fpr_sel = F.fuse_predict(z_select, tau_z, theta_z, theta_u).mean()
    assert fpr_sel == pytest.approx(0.01, abs=0.002)  # FPR realizzato sui select ~ target


def test_and_theta_z_capped_when_budget_exceeds_gate():
    rng = np.random.default_rng(5)
    z = rng.normal(size=(1000, 2))
    theta, capped = F.and_theta_z(z, tau_z=3.5, alpha=0.5)  # gate DAE strettissimo
    assert capped                        # alpha irraggiungibile -> capped


def test_build_apply_fusion_roundtrip():
    rng = np.random.default_rng(4)
    s_tr = rng.uniform(1e-4, 1e-2, 5000)
    l_tr = rng.normal(size=5000)
    s_sel = rng.uniform(1e-4, 1e-2, 5000)
    l_sel = rng.normal(size=5000)
    p = F.build_fusion(s_tr, l_tr, s_sel, l_sel, tau_dae=0.01, fpr_target=0.01,
                       alpha_and=0.005)
    flag = F.apply_fusion(p, s_sel, l_sel)
    assert flag.dtype == bool and len(flag) == 5000
    assert np.isfinite(p["tau_z"])       # tau_z sempre finito; theta_*/tau_hi_z possono essere inf
    assert p["tau_hi_z"] == float("inf")  # tau_hi non passato -> ramo spento (caso degenere v1)
    assert p["tau_hi"] is None


def test_build_apply_fusion_roundtrip_with_tau_hi():
    """Stesso roundtrip con il terzo ramo attivo: tau_hi_z deve risultare FINITO e la
    regola a tre rami deve rilevare almeno quanto quella a due rami sugli stessi dati."""
    rng = np.random.default_rng(9)
    s_tr = rng.uniform(1e-4, 1e-2, 5000)
    l_tr = rng.normal(size=5000)
    s_sel = rng.uniform(1e-4, 1e-2, 5000)
    l_sel = rng.normal(size=5000)
    tau_hi = float(np.percentile(s_sel, 99.8))
    p2 = F.build_fusion(s_tr, l_tr, s_sel, l_sel, tau_dae=0.01, fpr_target=0.01,
                        alpha_and=0.005)
    p3 = F.build_fusion(s_tr, l_tr, s_sel, l_sel, tau_dae=0.01, fpr_target=0.01,
                        alpha_and=0.005, tau_hi=tau_hi)
    assert np.isfinite(p3["tau_hi_z"])
    assert p3["tau_hi"] == tau_hi
    f2 = F.apply_fusion(p2, s_sel, l_sel)
    f3 = F.apply_fusion(p3, s_sel, l_sel)
    assert f3.sum() >= f2.sum()          # tre rami >= due rami, sempre (ramo additivo)


def test_perclass_dr_excludes_benign():
    flag = np.array([True, False, True, True])
    classes = np.array(["A", "A", "B", "Benign"])
    out = F.perclass_dr(flag, classes)
    assert out == {"A": 0.5, "B": 1.0}
    assert "Benign" not in out


@settings(max_examples=30, deadline=None)
@given(arrays(np.float64, (200, 2),
              elements=st.floats(-4, 4, allow_nan=False, allow_infinity=False)),
       st.floats(-1.0, 1.0), st.floats(-1.0, 1.0))
def test_fused_always_superset_property(z, tau_z, theta_z):
    andf = F.and_predict(z, tau_z, theta_z)
    fused = F.fuse_predict(z, tau_z, theta_z, 0.0)
    assert np.all(fused | ~andf)  # fused >= AND ovunque


@settings(max_examples=30, deadline=None)
@given(arrays(np.float64, (200, 2),
              elements=st.floats(-4, 4, allow_nan=False, allow_infinity=False)),
       st.floats(-1.0, 1.0), st.floats(-1.0, 1.0),
       st.floats(-1.0, 1.0), st.floats(-1.0, 1.0))
def test_fused_three_branches_always_superset_of_two(z, tau_z, theta_z, theta_union, tau_hi_z):
    """Proprieta' algebrica del refactoring v2 (Hypothesis, fuzz): qualunque combinazione di
    soglie, la regola a tre rami non e' MAI un sottoinsieme di quella a due rami — il terzo
    ramo (DAE-alto) e' strutturalmente additivo, mai un vincolo che restringe."""
    due = F.fuse_predict(z, tau_z, theta_z, theta_union)
    tre = F.fuse_predict(z, tau_z, theta_z, theta_union, tau_hi_z)
    assert np.all(tre | ~due)    # tre >= due ovunque
    assert tre.sum() >= due.sum()


def test_fusion_modes_recipe_shape():
    """FUSION_MODES codifica la RICETTA (percentili/budget), non valori numerici (precisazione
    vincolante B.1 del mandato fusione): entrambe le modalita' hanno le chiavi attese, A e' piu'
    conservativa di B (percentile AND piu' basso, alpha piu' stretto, union spenta), il ramo
    DAE-alto e' condiviso identico (stessa rete di sicurezza in entrambe le modalita')."""
    for name in ("A", "B"):
        spec = F.FUSION_MODES[name]
        assert set(spec) == {"tau_dae_pct", "alpha_and", "fpr_target", "tau_hi_pct"}
    a, b = F.FUSION_MODES["A"], F.FUSION_MODES["B"]
    assert a["tau_dae_pct"] < b["tau_dae_pct"]      # A: AND piu' rilassato in soglia-DAE (p97<p99)
    assert a["alpha_and"] < b["alpha_and"]          # A: budget FPR dell'AND piu' stretto
    assert a["fpr_target"] is None                  # A: ramo union spento
    assert b["fpr_target"] is not None              # B: ramo union ingaggiato
    assert a["tau_hi_pct"] == b["tau_hi_pct"]        # rete di sicurezza DAE-alto condivisa
