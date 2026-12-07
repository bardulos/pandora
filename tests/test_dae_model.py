"""Test dell'architettura DAE (lib/dae/model.py): conteggio parametri del modello Keras
reale == formula chiusa, shape/range degli output, componente MSE della loss composita."""
import numpy as np
import pytest

from lib.dae.evaluate import compute_n_params
from lib.dae.model import build_dae, make_dae_loss
from lib.utils import N_BINARY, N_CONTINUOUS, N_FEATURES


def _build(exp, mid, btl):
    return build_dae(
        n_features=N_FEATURES, btl=btl, exp=exp, mid=mid,
        n_continuous=N_CONTINUOUS, n_binary=N_BINARY,
        continuous_idx=list(range(N_CONTINUOUS)),
        binary_idx=list(range(N_CONTINUOUS, N_FEATURES)),
        l2_reg=1e-6, noise_std=0.05, noise_type="gaussian",
        loss_continuous="mse",
    )


@pytest.mark.parametrize("exp,mid,btl", [(96, 48, 8), (224, 80, 12), (40, 20, 6)])
def test_build_dae_param_count_matches_formula(exp, mid, btl):
    model, _enc = _build(exp, mid, btl)
    assert model.count_params() == compute_n_params(exp, mid, btl, N_FEATURES)


def test_build_dae_output_shape_and_binary_range():
    model, _enc = _build(96, 48, 8)
    x = np.zeros((4, N_FEATURES), dtype=np.float32)
    y = model(x, training=False).numpy()
    assert y.shape == (4, N_FEATURES)
    ybin = y[:, N_CONTINUOUS:]
    assert (ybin >= 0.0).all() and (ybin <= 1.0).all()  # sigmoid


def test_build_dae_rejects_inconsistent_dims():
    with pytest.raises(ValueError):
        build_dae(n_features=91, btl=8, exp=96, mid=48,
                  n_continuous=34, n_binary=50,  # 34+50 != 91
                  continuous_idx=list(range(34)), binary_idx=list(range(34, 84)))


def test_make_dae_loss_mse_component():
    import tensorflow as tf
    loss = make_dae_loss(list(range(2)), list(range(2, 5)), loss_continuous="mse")
    y_true = tf.constant([[0.0, 0.0, 1.0, 0.0, 1.0]])
    y_pred = tf.constant([[1.0, 1.0, 1.0, 0.0, 1.0]])  # cont err 1 ciascuna; bin perfette
    val = float(loss(y_true, y_pred).numpy()[0])
    assert val == pytest.approx(1.0, abs=1e-3)  # mean(1,1) + bce(~0)


def test_make_dae_loss_equals_numpy_closed_form():
    """La loss compilata coincide con la forma chiusa NumPy
    MSE/n_cont + BCE(clip 1e-7)/n_bin su un batch fisso (91 feature reali)."""
    import tensorflow as tf
    rng = np.random.default_rng(42)
    n_cont, n_bin = N_CONTINUOUS, N_BINARY
    y_true = rng.normal(size=(16, N_FEATURES)).astype(np.float32)
    y_true[:, n_cont:] = (y_true[:, n_cont:] > 0).astype(np.float32)
    y_pred = rng.normal(size=(16, N_FEATURES)).astype(np.float32)
    y_pred[:, n_cont:] = rng.uniform(0.0, 1.0, size=(16, n_bin)).astype(np.float32)

    loss = make_dae_loss(list(range(n_cont)), list(range(n_cont, N_FEATURES)))
    got = loss(tf.constant(y_true), tf.constant(y_pred)).numpy()

    diff = y_true[:, :n_cont] - y_pred[:, :n_cont]
    mse = np.sum(diff * diff, axis=-1) / n_cont
    p = np.clip(y_pred[:, n_cont:], 1e-7, 1.0 - 1e-7)
    t = y_true[:, n_cont:]
    bce = -(t * np.log(p) + (1.0 - t) * np.log(1.0 - p))
    expected = mse + np.sum(bce, axis=-1) / n_bin
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)


def test_loss_continuous_only_mse():
    with pytest.raises(ValueError):
        make_dae_loss(list(range(2)), list(range(2, 5)), loss_continuous="huber")
    with pytest.raises(ValueError):
        build_dae(n_features=91, btl=8, exp=96, mid=48,
                  n_continuous=34, n_binary=57,
                  continuous_idx=list(range(34)), binary_idx=list(range(34, 91)),
                  loss_continuous="huber")
