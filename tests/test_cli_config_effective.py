"""Test dedicato di `config_effective.yaml` (refactoring 2026-07-13, task B4 — Q4/R4).

Contratto: `run_orchestrator` salva in out_dir SIA lo snapshot PRE-merge (`config.yaml`,
byte-identico allo yaml sorgente, override NON inclusi — comportamento storico invariato)
SIA il config EFFETTIVO post-override/post-resolve (`config_effective.yaml`).
"""
import sys

import yaml

from lib import cli


def dummy_run(cfg):
    assert cfg["patience"] == 50  # lo stage vede il valore post-override


def test_snapshot_pre_merge_e_config_effettivo(tmp_path, monkeypatch):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    src = tmp_path / "demo.yaml"
    src.write_text(f"stage: demo\nout_dir: {out_dir}\npatience: 17\n")

    monkeypatch.setattr(sys, "argv",
                        ["prog", str(src), "--override", "patience=50"])
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "demo_stage_mod.py").write_text(
        "def run(cfg):\n    assert cfg['patience'] == 50\n")

    cli.run_orchestrator({"demo": ("demo_stage_mod", "run")}, set(), "test-eff", tmp_path)

    # pre-merge: byte-identico alla sorgente, override assente (come sempre)
    assert (out_dir / "config.yaml").read_bytes() == src.read_bytes()
    # effettivo: override presente + campi risolti
    eff = yaml.safe_load((out_dir / "config_effective.yaml").read_text())
    assert eff["patience"] == 50
    assert eff["stage"] == "demo"
    assert eff["project_root"] == str(tmp_path)
