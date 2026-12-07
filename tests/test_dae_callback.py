"""Test della logica di PrAucCallback (lib/dae/callback.py): tracking del best-AP,
restore-best-weights, early-stop su patience, filtro non-apprendimento.

L'AP per-epoca e' iniettato (ap_fn) e i pesi sono un fake: si testa la LOGICA di
selezione/stop senza addestrare TF (il training reale e' coperto dal dry-run, Step 5).
"""
import math

import pytest

from lib.dae.callback import PrAucCallback


class FakeModel:
    """Sostituto di tf.keras.Model: espone solo get/set_weights e stop_training."""
    def __init__(self):
        self.current = None      # "pesi" correnti (impostati dal test prima di ogni epoca)
        self.restored = None     # pesi ripristinati da on_train_end
        self.stop_training = False

    def get_weights(self):
        return self.current

    def set_weights(self, w):
        self.restored = w


def _run(cb, aps, weights_per_epoch=None):
    """Simula il loop Keras: per ogni epoca imposta i pesi correnti e chiama on_epoch_end,
    fermandosi quando il callback setta stop_training."""
    fake = FakeModel()
    cb.set_model(fake)
    for e, ap in enumerate(aps):
        fake.current = (weights_per_epoch[e] if weights_per_epoch else [f"epoch{e}"])
        cb._inject_ap = ap
        cb.on_epoch_end(e)
        if fake.stop_training:
            break
    cb.on_train_end()
    return fake


def _cb(patience=10, prevalence=0.0, min_epochs=10_000, margin=0.0):
    # ap_fn legge il valore iniettato dal loop di test
    return PrAucCallback(ap_fn=lambda cb=None: None, patience=patience,
                         prevalence=prevalence, min_epochs=min_epochs, margin=margin,
                         _test_inject=True)


def test_best_epoch_is_argmax_ap():
    cb = _cb()
    _run(cb, [0.4, 0.6, 0.5, 0.7, 0.65])
    assert cb.best_epoch == 3
    assert cb.best_ap == pytest.approx(0.7)


def test_restore_best_weights_restores_best_epoch():
    cb = _cb()
    fake = _run(cb, [0.4, 0.7, 0.5])  # best epoca 1
    assert fake.restored == ["epoch1"]


def test_early_stop_after_patience_without_improvement():
    cb = _cb(patience=2)
    fake = _run(cb, [0.4, 0.5, 0.6, 0.6, 0.6, 0.6])
    assert cb.best_epoch == 2
    assert fake.stop_training is True
    assert cb.stopped_epoch == 4  # 2 epoche senza miglioramento dopo il best


def test_no_stop_while_improving():
    cb = _cb(patience=2)
    fake = _run(cb, [0.4, 0.5, 0.6, 0.7])
    assert fake.stop_training is False
    assert cb.best_epoch == 3


def test_non_learning_filter_stops_and_flags():
    # AP ~ prevalenza per 5 epoche -> non apprende -> stop + flag
    cb = _cb(patience=100, prevalence=0.37, min_epochs=5, margin=0.05)
    fake = _run(cb, [0.37, 0.36, 0.37, 0.38, 0.37, 0.37])
    assert cb.filter_reason == "non_learning"
    assert fake.stop_training is True


def test_learning_seed_not_flagged():
    cb = _cb(patience=100, prevalence=0.37, min_epochs=5, margin=0.05)
    _run(cb, [0.37, 0.45, 0.55, 0.62, 0.66, 0.70])
    assert cb.filter_reason is None
    assert cb.best_ap == pytest.approx(0.70)


def test_nan_ap_does_not_become_best():
    cb = _cb()
    _run(cb, [0.5, float("nan"), 0.4])
    assert cb.best_epoch == 0
    assert cb.best_ap == pytest.approx(0.5)
