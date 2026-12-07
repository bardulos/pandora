"""A6/AD1 — alert interpretability (emit_alerts: branch + families + never-without-a-clue + lazy).
A7 — AlertRateMonitor (rolling window + EMA). Self-contained (numpy+infer only)."""
import io
import json
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import infer

_W = Path(__file__).resolve().parent.parent / "models" / "production" / "cse"
FEATURE_ORDER = json.loads((_W / "feature_order.json").read_text())["order"]


def _w_synth():
    return {"mu_R": np.zeros(91, np.float32), "sigma_R": np.ones(91, np.float32),
            "feature_order": FEATURE_ORDER}


def _params():
    rng = np.random.default_rng(0)
    n = 3000
    return infer.build_fusion_modes(
        rng.uniform(1e-4, 1e-2, n), rng.normal(size=n),
        rng.uniform(1e-4, 1e-2, n), rng.normal(size=n))["B"]   # Mod B: union active


# ============================================================ emit_alerts

def test_emit_alerts_never_without_clue():
    """Diffuse anomaly (no feature > sigma_k): it still reports the feature with the largest magnitude."""
    w, p = _w_synth(), _params()
    rows = [{"PROTOCOL": "6"}]
    s_dae = np.array([5e-2], np.float32)
    logit_pa = np.array([5.0], np.float32)
    anomaly = np.array([True])
    X = np.zeros((1, 91), np.float32)
    Y_hat = np.full((1, 91), 0.5, np.float32)                  # residual 0.5 everywhere, none > 3 sigma
    out = io.StringIO()
    infer.emit_alerts(rows, anomaly, s_dae, logit_pa, X, Y_hat, w, p, out, sigma_k=3.0)
    assert "[ALERT]" in out.getvalue()                          # never without a clue


def test_emit_alerts_lazy_no_anomaly_no_output():
    w, p = _w_synth(), _params()
    out = io.StringIO()
    infer.emit_alerts([{"PROTOCOL": "6"}], np.array([False]), np.array([1e-3], np.float32),
                      np.array([0.0], np.float32), np.zeros((1, 91), np.float32),
                      np.zeros((1, 91), np.float32), w, p, out)
    assert out.getvalue() == ""


@pytest.mark.parametrize("name,fam", [
    ("icmp_echo", "ICMP"), ("icmp_other", "ICMP"),
    ("client_syn", "flag-TCP-client"), ("server_ack", "flag-TCP-server"),
    ("IN_BYTES", "volumi"), ("SRC_TO_DST_IAT_AVG", "inter-arrivo"),
    ("MAX_TTL", "TTL"), ("L4_DST_PORT", "porta"), ("l7_5", "protocollo-L7"),
    ("is_dns_flow", "DNS"), ("has_ttl", "presenza-campo"), ("proto_tcp", "protocollo"),
])
def test_feature_family(name, fam):
    assert infer._feature_family(name) == fam


def test_every_feature_has_a_family():
    for name in FEATURE_ORDER:
        assert infer._feature_family(name) != "altro", f"{name} senza famiglia"


@settings(max_examples=40, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=30))
def test_fuzz_emit_alerts_never_crashes(flags):
    w, p = _w_synth(), _params()
    n = len(flags)
    rng = np.random.default_rng(len(flags))
    rows = [{"PROTOCOL": "6"} for _ in range(n)]
    anomaly = np.array(flags)
    s_dae = rng.uniform(1e-4, 1e-1, n).astype(np.float32)
    logit_pa = rng.normal(size=n).astype(np.float32)
    X = rng.standard_normal((n, 91)).astype(np.float32)
    Y_hat = rng.standard_normal((n, 91)).astype(np.float32)
    infer.emit_alerts(rows, anomaly, s_dae, logit_pa, X, Y_hat, w, p, io.StringIO())


# ============================================================ AlertRateMonitor (A7)

def test_alert_rate_monitor_window_and_ema():
    m = infer.AlertRateMonitor(window_s=10.0, ema_alpha=0.5)
    s0 = m.update(0.0, 100, 1)
    assert s0["window_rate"] == pytest.approx(0.01)
    assert s0["ema_rate"] == pytest.approx(0.01)
    s1 = m.update(5.0, 100, 3)
    assert s1["window_rate"] == pytest.approx(4 / 200)          # (1+3)/(100+100)
    assert s1["ema_rate"] == pytest.approx(0.5 * 0.01 + 0.5 * 0.03)
    s2 = m.update(20.0, 100, 0)                                 # evicts the batches with t<10 (0 and 5)
    assert s2["flows_window"] == 100 and s2["alerts_window"] == 0
    assert s2["window_rate"] == 0.0
    assert s2["ema_rate"] == pytest.approx(0.5 * 0.02 + 0.5 * 0.0)


def test_alert_rate_monitor_format_and_zero_flows():
    m = infer.AlertRateMonitor()
    s = m.update(0.0, 0, 0)                                     # no flows -> no division by 0
    assert s["window_rate"] == 0.0 and s["ema_rate"] == 0.0
    line = m.format_line("2026-07-12T00:00:00", s)
    assert line.startswith("[RATE]") and "tasso_alert" in line


@settings(max_examples=50, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 200), st.integers(0, 200)), min_size=1, max_size=50))
def test_fuzz_rates_in_unit_interval(batches):
    m = infer.AlertRateMonitor(window_s=100.0)
    t = 0.0
    for n_flows, n_alerts in batches:
        n_alerts = min(n_alerts, n_flows)                      # alerts never exceed flows
        s = m.update(t, n_flows, n_alerts)
        t += 1.0
        assert 0.0 <= s["window_rate"] <= 1.0
        assert 0.0 <= s["ema_rate"] <= 1.0
