"""Builder MLP del secondo stadio (lib/secondo_stadio/model.py): larghezze del funnel
(troncamento intero, contratto legacy), n_par in forma chiusa == count_params() del
modello Keras reale, dropout presente solo se > 0."""
import pytest

from lib.secondo_stadio import constants as C
from lib.secondo_stadio.model import build_mlp, count_mlp_params, funnel_widths


def test_funnel_widths_legacy_truncation():
    # contratto legacy: 150 * 0.9084...^k -> 150, 136, 123, 112 (troncamento int)
    assert funnel_widths(150, 4, 0.9084361781497439) == [150, 136, 123, 112]
    assert funnel_widths(3, 4, 0.3) == [3, 1, 1, 1]  # mai sotto 1


@pytest.mark.parametrize("h1,n_layers,ratio,dropout", [
    (150, 4, 0.9084361781497439, 0.0931),
    (64, 2, 0.30, 0.0),
    (384, 3, 0.95, 0.3),
])
def test_count_mlp_params_matches_keras(h1, n_layers, ratio, dropout):
    params = {"h1": h1, "n_layers": n_layers, "ratio": ratio,
              "dropout": dropout, "l2_reg": C.L2_FIXED_S2}
    model = build_mlp(params)
    assert model.count_params() == count_mlp_params(h1, n_layers, ratio)


def test_dropout_layers_only_if_positive():
    base = {"h1": 64, "n_layers": 2, "ratio": 0.5, "l2_reg": 0.0}
    with_do = build_mlp({**base, "dropout": 0.1})
    without = build_mlp({**base, "dropout": 0.0})
    names_with = [l.name for l in with_do.layers]
    names_without = [l.name for l in without.layers]
    assert any(n.startswith("drop_") for n in names_with)
    assert not any(n.startswith("drop_") for n in names_without)


def test_output_is_single_sigmoid():
    model = build_mlp({"h1": 32, "n_layers": 2, "ratio": 0.5,
                       "dropout": 0.0, "l2_reg": 0.0})
    out = model.layers[-1]
    assert out.units == 1
    assert out.activation.__name__ == "sigmoid"
    assert model.input_shape == (None, C.PHI_DIM)
