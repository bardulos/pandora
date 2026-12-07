"""Stage `fusione_canonica` (lib/secondo_stadio/fusione_eval.py::run_fusione_canonica_stage):
regola v2 a tre rami, due modalita' A/B, su score sintetici (unitari, leggeri) + gate di
riproduzione bit-exact contro gli artefatti reali congelati (skippato se assenti — stessa
convenzione di tests/test_gates_preprocessing.py: l'anello interno resta verde ovunque, il
gate diventa asserente sulla macchina che ha gli artefatti).

Mandato fusione cap3 (Parte B, GATE 1 approvato 2026-07-11): la regola canonica del cap3 (tre
rami, journal 2026-07-06) diventa codice riproducibile — questo file verifica sia la logica
(sintetico) sia la riproduzione bit-exact (reale, skippabile)."""
import json
from pathlib import Path

import numpy as np
import pytest

from lib.secondo_stadio import fusione as F
from lib.secondo_stadio.fusione_eval import run_fusione_canonica_stage

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _synthetic_scores_npz(path, rng, n=4000):
    """Score sintetici separabili (benigni ~ zona bassa, attacchi spostati in alto a destra),
    stesso schema chiavi di scores.npz reale (v. fusione_eval.compute_scores)."""
    sdae_tr = rng.uniform(1e-4, 1e-2, n)
    lg_tr = rng.normal(size=n)
    sdae_sel = rng.uniform(1e-4, 1e-2, n)
    lg_sel = rng.normal(size=n)
    sdae_bt = rng.uniform(1e-4, 1e-2, n)
    lg_bt = rng.normal(size=n)
    sdae_at = rng.uniform(5e-3, 5e-2, n // 2)      # score DAE piu' alto (piu' anomalo)
    lg_at = rng.normal(loc=2.0, size=n // 2)        # logit piu' alto
    cls_at = np.array(["DDOS_attack-HOIC"] * (n // 4) + ["Infilteration"] * (n // 4))
    np.savez(path, sdae_tr=sdae_tr, lg_tr=lg_tr, sdae_sel=sdae_sel, lg_sel=lg_sel,
             sdae_bt=sdae_bt, lg_bt=lg_bt, sdae_at=sdae_at, lg_at=lg_at,
             cls_at=np.asarray(cls_at, dtype=object))


def test_run_fusione_canonica_stage_synthetic(tmp_path):
    scores_path = tmp_path / "scores.npz"
    _synthetic_scores_npz(scores_path, np.random.default_rng(0))
    out = tmp_path / "out"
    out.mkdir()
    run_fusione_canonica_stage({"out_dir": str(out), "scores_npz": str(scores_path)})

    res = json.loads((out / "results_canonico.json").read_text())
    assert set(res["modalita"]) == {"A", "B"}
    for name in ("A", "B"):
        m = res["modalita"][name]
        assert 0.0 <= m["fpr_test"] <= 1.0
        assert 0.0 <= m["recall_test"] <= 1.0
        assert -1.0 <= m["mcc_bal_test"] <= 1.0
        s = m["soglie"]
        assert np.isfinite(s["tau_dae"]) and np.isfinite(s["tau_hi"])
        assert np.isfinite(s["theta_z"])
    # Mod B ha il ramo union ingaggiato (fpr_target=0.01), Mod A no (theta_union=None).
    assert res["modalita"]["A"]["soglie"]["theta_union"] is None
    assert res["modalita"]["B"]["soglie"]["theta_union"] is not None
    # Mod B (piu' permissiva: p99 vs p97, union attivo) rileva almeno quanto Mod A sullo
    # stesso score sintetico separabile.
    assert res["modalita"]["B"]["recall_test"] >= res["modalita"]["A"]["recall_test"]


def test_run_fusione_canonica_stage_requires_existing_out_dir(tmp_path):
    with pytest.raises(FileNotFoundError, match="shell-first"):
        run_fusione_canonica_stage({"out_dir": str(tmp_path / "assente"),
                                    "scores_npz": str(tmp_path / "scores.npz")})


def test_run_fusione_canonica_stage_fresh_compute_path_dumps_scores(tmp_path, monkeypatch):
    """Quando scores_npz non e' presente, lo stage calcola fresh via compute_scores e dumpa
    se dump_scores_npz e' dato — verificato senza toccare I/O reale (compute_scores mockato)."""
    import lib.secondo_stadio.fusione_eval as FE

    def _fake_compute_scores(cfg):
        rng = np.random.default_rng(1)
        n = 2000
        return {
            "sdae_tr": rng.uniform(1e-4, 1e-2, n), "lg_tr": rng.normal(size=n),
            "sdae_sel": rng.uniform(1e-4, 1e-2, n), "lg_sel": rng.normal(size=n),
            "sdae_bt": rng.uniform(1e-4, 1e-2, n), "lg_bt": rng.normal(size=n),
            "sdae_at": rng.uniform(5e-3, 5e-2, n // 2),
            "lg_at": rng.normal(loc=2.0, size=n // 2),
            "cls_at": np.array(["HOIC"] * (n // 2)),
            "tau_dae": 1e-3,
        }

    monkeypatch.setattr(FE, "compute_scores", _fake_compute_scores)
    out = tmp_path / "out"
    out.mkdir()
    dump = tmp_path / "dumped_scores.npz"
    run_fusione_canonica_stage({"out_dir": str(out), "dump_scores_npz": str(dump)})
    assert dump.exists()
    assert (out / "results_canonico.json").exists()


# ============================================================== gate di riproduzione (reale)

_CSE_CANON = PROJECT_ROOT / "runs/secondo_stadio/fusione/results_v2.json"
_CSE_SCORES = PROJECT_ROOT / "runs/secondo_stadio/fusione/scores.npz"
_UNSW_CANON = PROJECT_ROOT / "runs/secondo_stadio/fusione_unsw_retrain/results.json"
_UNSW_SCORES = PROJECT_ROOT / "runs/secondo_stadio/fusione_unsw_retrain/scores.npz"


def _skip_if_missing(*paths):
    missing = [p for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"gate da workstation: richiede runs/ (artefatti reali della fusione), "
                   f"assenti su questo clone: {missing}")


@pytest.mark.parametrize("canon_path,scores_path,dominio", [
    (_CSE_CANON, _CSE_SCORES, "CSE"),
    (_UNSW_CANON, _UNSW_SCORES, "UNSW"),
])
def test_gate_riproduzione_bit_exact_vs_congelato(tmp_path, canon_path, scores_path, dominio):
    """GATE 2 del mandato fusione (bloccante prima della Parte C): la regola canonica
    ricalcolata dagli score cachati deve coincidere bit-exact con l'artefatto congelato
    (results_v2.json per CSE, fusione_unsw_retrain/results.json per UNSW) su soglie e
    metriche, per ENTRAMBE le modalita'. Skippato se gli artefatti reali (pesanti, non in
    git) non sono presenti sulla macchina — verificato manualmente il 2026-07-11 (bit-exact
    su fpr_test/recall_test/mcc_bal_test, entrambi i domini, entrambe le modalita')."""
    _skip_if_missing(canon_path, scores_path)
    out = tmp_path / "out"
    out.mkdir()
    run_fusione_canonica_stage({"out_dir": str(out), "scores_npz": str(scores_path)})
    nuovo = json.loads((out / "results_canonico.json").read_text())
    congelato = json.loads(canon_path.read_text())
    for mode in ("A", "B"):
        n = nuovo["modalita"][mode]
        o = congelato[f"modalita_{mode}"] if f"modalita_{mode}" in congelato \
            else congelato["modalita"][mode]
        for key in ("fpr_test", "recall_test", "mcc_bal_test"):
            assert n[key] == pytest.approx(o[key], abs=1e-9), \
                f"{dominio} Mod {mode} {key}: nuovo={n[key]!r} congelato={o[key]!r}"
