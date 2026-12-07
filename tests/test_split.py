"""PT4 — invarianti dello split semi-supervisionato cluster-aware."""

import numpy as np
import pytest

from lib.preprocessing.split import semisupervised_split

FEATS = ["f0", "f1", "f2"]


def _split(df, seed=42):
    return semisupervised_split(df, feature_cols=FEATS, seed=seed)


def test_no_malicious_in_train(synthetic_clusters):
    train, val, test, _ = _split(synthetic_clusters)
    label = synthetic_clusters["Label"].to_numpy()
    assert (label[train] == 1).sum() == 0


def test_splits_partition_all_rows(synthetic_clusters):
    train, val, test, _ = _split(synthetic_clusters)
    total = len(train) + len(val) + len(test)
    assert total == len(synthetic_clusters)
    assert len(set(train) & set(val)) == 0
    assert len(set(train) & set(test)) == 0
    assert len(set(val) & set(test)) == 0


def test_clusters_not_split_across_partitions(synthetic_clusters):
    """Righe con feature identiche (stesso cluster) non si spezzano tra split."""
    train, val, test, _ = _split(synthetic_clusters)
    keys = synthetic_clusters[FEATS].apply(lambda r: tuple(r), axis=1).to_numpy()
    where = {}
    for name, idx in (("train", train), ("val", val), ("test", test)):
        for i in idx:
            where.setdefault(keys[i], set()).add(name)
    # ogni cluster benigno/malevolo-puro deve stare in un solo split;
    # il cluster mixed (Label 0 e 1 sullo stesso vettore) puo' stare in val+test ma mai train.
    for k, splits in where.items():
        assert "train" not in splits or splits == {"train"}, f"cluster {k} sia in train sia altrove"


def test_determinism_same_seed(synthetic_clusters):
    a = _split(synthetic_clusters, seed=42)
    b = _split(synthetic_clusters, seed=42)
    for x, y in zip(a[:3], b[:3]):
        np.testing.assert_array_equal(np.sort(x), np.sort(y))


def test_train_is_all_benign_and_cluster_stats(synthetic_clusters):
    train, val, test, stats = _split(synthetic_clusters)
    label = synthetic_clusters["Label"].to_numpy()
    assert (label[train] == 0).all()
    assert stats["n_total"] == stats["n_pure_benign"] + stats["n_pure_malicious"] + stats["n_mixed"]
    assert stats["n_mixed"] >= 1  # la fixture include un cluster mixed


def test_malicious_fracs_must_have_zero_train(synthetic_clusters):
    with pytest.raises(ValueError):
        semisupervised_split(synthetic_clusters, feature_cols=FEATS,
                             malicious_fracs=(0.5, 0.25, 0.25), seed=42)
