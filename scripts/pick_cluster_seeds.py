"""Pick extra cluster-split seeds for the split-variance runs, with the same rule as the official split_cluster.

    python scripts/pick_cluster_seeds.py            # 5 seeds

The official split_cluster is the most balanced of 500 assignment orders (``best_cluster_split``). A plain
``make_group_split(seed=1..5)`` would skip that balance check, so partition sizes and fake shares could be far off
and mix with the regime effect. Instead this script scores the same 500 orders and keeps the ``n`` best balanced
ones (>= 3 clusters in val and test) after the official one, each holding out a different set of clusters in test.

Passing these seeds to ``build_lsh_features.py --regime cluster --seed ... --clusters data/processed/topic_clusters.csv``
rebuilds exactly these splits (same ``make_group_split(clean, clusters, stratify=False, seed=s)`` call).

Output: reports/split_variance/cluster_seeds.json
"""

import argparse
import json
import sys

import pandas as pd

from fake_news import config
from fake_news.data import load_clean
from fake_news.data.cluster_split import balance_score
from fake_news.data.split import make_group_split

N_ORDERS = 500
OFFICIAL_SEED = 407     # reports/cluster_split/summary.json
OUT = config.PROJECT_ROOT / "reports" / "split_variance" / "cluster_seeds.json"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=5)
    args = ap.parse_args()

    clean = load_clean(columns=[])
    labels = clean.set_index("doc_id")["is_fake"]
    clusters = pd.read_csv(config.PROCESSED_DIR / "topic_clusters.csv").set_index("doc_id")["cluster"]
    rows = []
    for seed in range(N_ORDERS):
        split = make_group_split(clean, clusters, stratify=False, seed=seed)
        held = clusters.reindex(split.index)
        val, test = (frozenset(held[split == p].unique()) for p in ("val", "test"))
        if min(len(val), len(test)) < 3:
            continue
        rows.append(dict(seed=seed, score=balance_score(split, labels), val=val, test=test))
    rows.sort(key=lambda r: r["score"])

    official = next(r for r in rows if r["seed"] == OFFICIAL_SEED)
    chosen, seen = [], {official["test"]}
    for r in rows:
        if r["seed"] != OFFICIAL_SEED and r["test"] not in seen:
            chosen.append(r)
            seen.add(r["test"])
        if len(chosen) == args.n:
            break

    out = {"rule": "n best balance scores among 500 make_group_split(stratify=False) orders, >= 3 clusters in "
                   "val and test, each with a different set of test clusters, official seed excluded",
           "official": {"seed": OFFICIAL_SEED, "score": round(official["score"], 4)},
           "seeds": [r["seed"] for r in chosen],
           "details": [{"seed": r["seed"], "score": round(r["score"], 4), "val_clusters": sorted(map(int, r["val"])),
                        "test_clusters": sorted(map(int, r["test"]))} for r in chosen]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
