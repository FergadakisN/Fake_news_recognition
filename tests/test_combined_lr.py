"""Unit tests for the combined LR (SVD + embeddings + LSH features), on synthetic data."""

import numpy as np
import pandas as pd
import pytest

from fake_news.models import combined_lr as cl

FAKE_WORDS = "shocking unbelievable exposed secret truth".split()
REAL_WORDS = "reported according statement officials announced".split()
TOPIC = "senate vote election ballot campaign congress vaccine virus football league".split()


def make_data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    texts = [" ".join(rng.choice(TOPIC, 20).tolist() + rng.choice(FAKE_WORDS if f else REAL_WORDS, 4).tolist())
             for f in y]
    doc_ids = np.arange(1000, 1000 + n)
    lsh = pd.DataFrame({"fake_neighbor_share": np.clip(0.44 + 0.3 * (y - 0.5) + rng.normal(0, 0.1, n), 0, 1),
                        "max_jaccard": rng.uniform(0, 1, n),
                        "log_neighbor_count": np.log1p(rng.poisson(2, n))}, index=pd.Index(doc_ids, name="doc_id"))
    return texts, y, doc_ids, lsh


@pytest.fixture(scope="module")
def fitted():
    texts, y, ids, lsh = make_data()
    model = cl.CombinedLR(c=1.0, blocks=("svd", "lsh"), n_components=5).fit(texts, y, ids, lsh)
    return model, texts, y, ids, lsh


def test_predictions_are_probabilities_and_separate_the_classes(fitted):
    model, texts, y, ids, lsh = fitted
    p = model.predict_proba(texts, ids, lsh)
    assert p.shape == (len(texts),) and np.all((p >= 0) & (p <= 1))
    assert p[y == 1].mean() > 0.7 and p[y == 0].mean() < 0.3


def test_features_are_standardised_on_train(fitted):
    model, texts, _, ids, lsh = fitted
    Z = model.features(texts, ids, lsh)
    assert Z.shape == (len(texts), 5 + 3)
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-6)


def test_lsh_rows_follow_doc_ids_not_position(fitted):
    _, _, _, ids, lsh = fitted
    order = ids[::-1]
    assert np.array_equal(cl.lsh_vectors(lsh, order), lsh.loc[order, cl.LSH_COLUMNS].to_numpy())
    with pytest.raises(KeyError):
        cl.lsh_vectors(lsh, [-1])


def test_coefficients_are_named(fitted):
    coef = fitted[0].coefficients()
    assert list(coef.index[-3:]) == cl.LSH_COLUMNS and len(coef) == 8


def test_bad_blocks_rejected():
    with pytest.raises(ValueError):
        cl.CombinedLR(blocks=("svd", "tfidf"))
    with pytest.raises(ValueError):
        cl.CombinedLR(blocks=())
