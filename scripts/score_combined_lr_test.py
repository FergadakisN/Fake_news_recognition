"""Score the combined LR's saved predictions on val and TEST, for every regime that has a prediction file.

    python scripts/score_combined_lr_test.py

Reads data/processed/predictions/combined_lr__<regime>.csv (written by run_combined_lr.py; nothing is refitted)
and joins the true labels on doc_id. README rule 3: test is used once, at the end. Do not change the model after
looking at these numbers.

Output:
    reports/combined_lr/test_results.csv   regime, split, n, roc_auc, accuracy, f1, precision, recall, tn, fp, fn, tp
"""

import sys

import pandas as pd

from fake_news import config
from fake_news.data.load import load_labels
from fake_news.evaluation import evaluate_predictions, load_predictions
from fake_news.evaluation.predictions import prediction_path

MODEL_NAME = "combined_lr"
REPORT_DIR = config.PROJECT_ROOT / "reports" / "combined_lr"
COLUMNS = ("n", "roc_auc", "accuracy", "f1", "precision", "recall", "tn", "fp", "fn", "tp")


def main() -> int:
    labels = load_labels()
    rows = []
    for regime in config.REGIMES:
        if not prediction_path(MODEL_NAME, regime).exists():
            print(f"  {regime}: no predictions, skipped (run scripts/run_combined_lr.py --regime {regime})")
            continue
        preds = load_predictions(MODEL_NAME, regime)
        for split in ("val", "test"):
            s = evaluate_predictions(preds, split=split, labels=labels)
            rows.append({"regime": regime, "split": split, **{c: s[c] for c in COLUMNS}})
    if not rows:
        return 1
    table = pd.DataFrame(rows)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(REPORT_DIR / "test_results.csv", index=False)
    print(table.round(4).to_string(index=False))
    print(f"\nWrote reports/combined_lr/test_results.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
