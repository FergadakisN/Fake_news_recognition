"""Combined LR: one logistic regression on three feature blocks put side by side.

Input features of every article (all fitted on train only; val and test are only transformed):

1. ``svd``  - TF-IDF of ``content`` reduced with TruncatedSVD to ``n_components`` dense dimensions (LSA topics),
   L2-normalised. Same TF-IDF settings as Model C.
2. ``emb``  - the 384-d sentence embeddings (all-MiniLM-L6-v2, ``embeddings_for``), already L2-normalised.
3. ``lsh``  - the three LSH neighbour features from ``data/processed/features/lsh__<regime>.csv``:
   ``fake_neighbor_share``, ``max_jaccard`` and ``log1p(neighbor_count)`` (README: never use the share alone,
   log the count).

The blocks are concatenated and every column is standardised with the mean / std of the training rows, so the
L2 penalty of the logistic regression treats all columns alike. ``blocks`` picks a subset of the blocks, which
is how the ablations (each block alone, pairs) are run.

Typical use::

    from fake_news.models.combined_lr import CombinedLR, load_lsh_block

    lsh = load_lsh_block("grouped")                            # doc_id -> 3 LSH columns
    model = CombinedLR(c=1.0).fit(train.content, train.is_fake, train.doc_id, lsh)
    prob_fake = model.predict_proba(val.content, val.doc_id, lsh)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize

from fake_news import config

BLOCKS = ("svd", "emb", "lsh")
N_COMPONENTS = 200
DEFAULT_C = 1.0
LSH_COLUMNS = ["fake_neighbor_share", "max_jaccard", "log_neighbor_count"]
TFIDF_PARAMS = dict(max_features=50_000, min_df=5, max_df=0.5, sublinear_tf=True, stop_words="english",
                    dtype=np.float32)


# ---------------------------------------------------------------- feature blocks
def load_lsh_block(regime: str, seed: int | None = None) -> pd.DataFrame:
    """The LSH features of ``regime`` indexed by ``doc_id``, with the count log-transformed."""
    from fake_news.similarity.lsh_features import load_lsh_features

    f = load_lsh_features(regime, seed=seed).set_index("doc_id")
    return pd.DataFrame({"fake_neighbor_share": f["fake_neighbor_share"], "max_jaccard": f["max_jaccard"],
                         "log_neighbor_count": np.log1p(f["neighbor_count"])}, index=f.index)


def lsh_vectors(lsh: pd.DataFrame, doc_ids) -> np.ndarray:
    """Rows of ``lsh`` (from ``load_lsh_block``) aligned to ``doc_ids``. KeyError if any doc_id is missing."""
    want = np.asarray(doc_ids, dtype=np.int64)
    pos = lsh.index.get_indexer(want)
    if (pos < 0).any():
        raise KeyError(f"{int((pos < 0).sum()):,} doc_ids have no LSH features (e.g. {want[pos < 0][:5].tolist()})")
    return lsh[LSH_COLUMNS].to_numpy(dtype=np.float64)[pos]


def embedding_vectors(doc_ids) -> np.ndarray:
    from fake_news.features.embeddings import embeddings_for

    return embeddings_for(doc_ids)


class SVDFeatures:
    """TF-IDF -> TruncatedSVD -> L2 normalisation, fitted on train."""

    def __init__(self, n_components: int = N_COMPONENTS, seed: int = config.SEED):
        self.n_components, self.seed = n_components, seed

    def fit_transform(self, texts) -> np.ndarray:
        self.tfidf = TfidfVectorizer(**TFIDF_PARAMS)
        X = self.tfidf.fit_transform(texts)
        self.svd = TruncatedSVD(n_components=self.n_components, random_state=self.seed)
        return normalize(self.svd.fit_transform(X))

    def transform(self, texts) -> np.ndarray:
        return normalize(self.svd.transform(self.tfidf.transform(texts)))

    @property
    def explained_variance(self) -> float:
        return float(self.svd.explained_variance_ratio_.sum())


def feature_names(blocks, n_components: int) -> list[str]:
    names = {"svd": [f"svd_{i}" for i in range(n_components)],
             "emb": [f"emb_{i}" for i in range(384)],
             "lsh": list(LSH_COLUMNS)}
    return [n for b in blocks for n in names[b]]


def stack(parts: dict[str, np.ndarray], blocks) -> np.ndarray:
    """Concatenate the chosen blocks (in ``BLOCKS`` order) into one dense matrix."""
    return np.hstack([parts[b] for b in BLOCKS if b in blocks]).astype(np.float64)


# ---------------------------------------------------------------- classifier
def fit_lr(Z: np.ndarray, y, c: float) -> LogisticRegression:
    return LogisticRegression(C=c, max_iter=5000).fit(Z, np.asarray(y))


class CombinedLR:
    """Standardised [SVD | embeddings | LSH] features + one logistic regression. Fit on train only."""

    def __init__(self, c: float = DEFAULT_C, blocks=BLOCKS, n_components: int = N_COMPONENTS,
                 seed: int = config.SEED):
        if not blocks or set(blocks) - set(BLOCKS):
            raise ValueError(f"blocks must be a non-empty subset of {BLOCKS}, got {blocks!r}")
        blocks = tuple(b for b in BLOCKS if b in blocks)
        self.c, self.blocks, self.n_components, self.seed = c, blocks, n_components, seed
        self.svd = SVDFeatures(n_components, seed) if "svd" in blocks else None

    def _parts(self, texts, doc_ids, lsh, fit: bool) -> dict[str, np.ndarray]:
        parts = {}
        if "svd" in self.blocks:
            parts["svd"] = self.svd.fit_transform(texts) if fit else self.svd.transform(texts)
        if "emb" in self.blocks:
            if doc_ids is None:
                raise ValueError("the 'emb' block needs the doc_ids of the texts")
            parts["emb"] = embedding_vectors(doc_ids)
        if "lsh" in self.blocks:
            if lsh is None or doc_ids is None:
                raise ValueError("the 'lsh' block needs doc_ids and the LSH table (load_lsh_block)")
            parts["lsh"] = lsh_vectors(lsh, doc_ids)
        return parts

    def features(self, texts, doc_ids=None, lsh: pd.DataFrame | None = None) -> np.ndarray:
        """Standardised feature matrix of new articles (after ``fit``)."""
        return self.scaler.transform(stack(self._parts(texts, doc_ids, lsh, fit=False), self.blocks))

    def fit(self, texts, y, doc_ids=None, lsh: pd.DataFrame | None = None) -> "CombinedLR":
        Z = stack(self._parts(texts, doc_ids, lsh, fit=True), self.blocks)
        self.scaler = StandardScaler().fit(Z)
        self.lr = fit_lr(self.scaler.transform(Z), y, self.c)
        return self

    def predict_proba(self, texts, doc_ids=None, lsh: pd.DataFrame | None = None) -> np.ndarray:
        """P(fake) of each article."""
        return self.lr.predict_proba(self.features(texts, doc_ids, lsh))[:, 1]

    def coefficients(self) -> pd.Series:
        """LR weight of every (standardised) feature."""
        return pd.Series(self.lr.coef_[0], index=feature_names(self.blocks, self.n_components))
