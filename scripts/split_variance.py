"""Mean +- std of a model's val (and, if asked, test) scores over several splits per regime (official split + seeded splits).

    python scripts/split_variance.py                       # model combined_lr
    python scripts/split_variance.py --model model_c       # any model that follows the same file naming

Splits per regime (the same for every model, so models and regimes can be compared):
    official   split_<regime> from splits.csv          predictions <model>__<regime>.csv
    seeds      random, grouped: 1 2 3 4 5               predictions <model>_seed<N>__<regime>.csv
               cluster: reports/split_variance/cluster_seeds.json (5 balanced assignment orders,
               scripts/pick_cluster_seeds.py)

The seeded splits are built by build_lsh_features.py --seed (its lsh__<regime>__seed<N>.csv carries the split), and
the model is run on them, choosing its hyperparameters on their own val (run_combined_lr.py --seed N --no-ablations).
Only val is scored by default; pass --partitions val test for the final test scores (README rule 3).

Outputs:
    reports/split_variance/<model>_runs.csv      one row per (regime, seed, partition) with all metrics
    reports/split_variance/<model>_summary.csv   per (regime, partition): runs, mean and std of each metric
"""

import argparse
import json
import sys

import pandas as pd

from fake_news import config
from fake_news.data.load import load_labels
from fake_news.evaluation import evaluate_predictions
from fake_news.evaluation.predictions import prediction_path

REPORT_DIR = config.PROJECT_ROOT / "reports" / "split_variance"
METRICS = ("roc_auc", "accuracy", "f1", "precision", "recall")
DEFAULT_SEEDS = (1, 2, 3, 4, 5)


def seeds_for(regime: str) -> list[int]:
    if regime == "cluster":
        path = REPORT_DIR / "cluster_seeds.json"
        if not path.exists():
            sys.exit(f"{path} not found: run python scripts/pick_cluster_seeds.py")
        return json.loads(path.read_text())["seeds"]
    return list(DEFAULT_SEEDS)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="combined_lr")
    ap.add_argument("--partitions", nargs="+", choices=("val", "test"), default=["val"],
                    help="partitions to score (default: val only; test is scored only when asked for)")
    ap.add_argument("--out", default=None, help="name of the output files (default: the model name)")
    args = ap.parse_args()
    out = args.out or args.model

    labels = load_labels()
    rows, missing = [], []
    for regime in config.REGIMES:
        for seed in [None, *seeds_for(regime)]:
            name = args.model if seed is None else f"{args.model}_seed{seed}"
            path = prediction_path(name, regime)
            if not path.exists():
                missing.append(path.name)
                continue
            preds = pd.read_csv(path)
            for part in args.partitions:
                s = evaluate_predictions(preds, split=part, labels=labels)
                rows.append({"regime": regime, "seed": "official" if seed is None else seed, "partition": part,
                             "n": s["n"], **{m: s[m] for m in METRICS}})
    if missing:
        print(f"missing prediction files (skipped): {', '.join(missing)}")
    if not rows:
        return 1
    runs = pd.DataFrame(rows)
    summary = runs.groupby(["regime", "partition"], sort=False).agg(
        runs=("seed", "size"), **{f"{m}_{f}": (m, f) for m in METRICS for f in ("mean", "std")}).reset_index()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    runs.round(4).to_csv(REPORT_DIR / f"{out}_runs.csv", index=False)
    summary.round(4).to_csv(REPORT_DIR / f"{out}_summary.csv", index=False)

    pretty = summary[["regime", "partition", "runs"]].copy()
    for m in METRICS:
        pretty[m] = [f"{a:.3f} +- {b:.3f}" for a, b in zip(summary[f"{m}_mean"], summary[f"{m}_std"])]
    print(pretty.to_string(index=False))
    print(f"\nWrote reports/split_variance/{out}_runs.csv and _summary.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
