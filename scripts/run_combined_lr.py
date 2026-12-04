"""Combined LR: logistic regression on [TF-IDF + SVD | sentence embeddings | LSH features]. Tune on val, save predictions.

    python scripts/run_combined_lr.py --regime grouped    # chooses C on this split's own val; also random, cluster
    python scripts/run_combined_lr.py --regime grouped --seed 1 --no-ablations   # a split generated from a seed

--seed N (split-variance runs): the split is read from the `split` column of
data/processed/features/lsh__<regime>__seed<N>.csv (built by build_lsh_features.py --seed N), so the model uses
exactly the split the LSH features were built on. Outputs are
tagged: model name combined_lr_seed<N>, reports/combined_lr/<regime>__seed<N>_*.

Design: with --design compare (default) every C in C_GRID is scored on this split's own val and the C with the best
ROC-AUC of the full model is chosen (ties: smallest C). No article of the split's test partition influences C.
--design fixed instead reads C from reports/combined_lr/grouped_summary.json (it would let articles of other splits'
test sets influence C).

Ablations: every non-empty subset of the blocks (svd, emb, lsh) is also fitted over C_GRID and scored on val, so the
report can show what each feature block adds. Only the full model writes predictions.

Steps (everything fitted on TRAIN only):
    1. TF-IDF of content -> TruncatedSVD (200 dims) -> L2-normalised; embeddings from the cache; LSH features from
       data/processed/features/lsh__<regime>.csv (count log1p-transformed)
    2. per block subset: StandardScaler on the train rows, logistic regression for each C
    3. the chosen full model predicts val + test (test is predicted, never scored here: README rule 3)

Outputs:
    reports/combined_lr/<regime>_tuning.csv        every (blocks, C) on val
    reports/combined_lr/<regime>_coefficients.csv  LR weights of the chosen model (LSH weights + per-block norms)
    reports/combined_lr/<regime>_summary.json      chosen C, val metrics, best ablation per block subset, timings
    data/processed/predictions/combined_lr__<regime>.csv   doc_id, split, prob_fake (val + test)
"""

import argparse
import itertools
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from fake_news import config
from fake_news.data import load_dataset
from fake_news.evaluation import evaluate, save_predictions
from fake_news.models import combined_lr as cl

C_GRID = (0.01, 0.1, 1.0, 10.0)
DESIGN_REGIME = "grouped"
MODEL_NAME = "combined_lr"
REPORT_DIR = config.PROJECT_ROOT / "reports" / "combined_lr"
METRICS = ("roc_auc", "accuracy", "f1", "precision", "recall")
FULL = "+".join(cl.BLOCKS)


def scores(y, p) -> dict:
    s = evaluate(y, p)
    return {m: round(float(s[m]), 4) for m in METRICS}


def subsets(blocks):
    return [c for r in range(1, len(blocks) + 1) for c in itertools.combinations(blocks, r)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regime", default=DESIGN_REGIME, choices=config.REGIMES)
    ap.add_argument("--design", choices=("compare", "fixed"), default=None,
                    help=f"compare: choose C on this split's own val (default); fixed: keep the C chosen on {DESIGN_REGIME}")
    ap.add_argument("--no-ablations", action="store_true", help="fit only the full model (all three blocks)")
    ap.add_argument("--seed", type=int, default=None,
                    help="use the split generated from this seed (from lsh__<regime>__seed<N>.csv)")
    args = ap.parse_args()
    design = args.design or "compare"
    tag = args.regime + (f"__seed{args.seed}" if args.seed is not None else "")
    model_name = MODEL_NAME + (f"_seed{args.seed}" if args.seed is not None else "")
    if design == "compare":
        c_grid = C_GRID
    else:
        path = REPORT_DIR / f"{DESIGN_REGIME}_summary.json"
        if not path.exists():
            sys.exit(f"{path} not found: run `python scripts/run_combined_lr.py --regime {DESIGN_REGIME}` first.")
        c_grid = (json.loads(path.read_text())["c"],)
    timings = {}

    t = time.time()
    try:
        lsh = cl.load_lsh_block(args.regime, seed=args.seed)
    except (FileNotFoundError, KeyError, ValueError) as e:
        sys.exit(str(e))
    if args.seed is None:
        df = load_dataset(args.regime, columns=["content"])
    else:   # the split the LSH features were built on
        from fake_news.data import load_clean
        from fake_news.similarity.lsh_features import load_lsh_features

        split = load_lsh_features(args.regime, seed=args.seed)[["doc_id", "split"]]
        df = load_clean(columns=["content"]).merge(split, on="doc_id", how="inner", validate="one_to_one")
    train, val, test = (df[df.split == s].reset_index(drop=True) for s in config.SPLIT_NAMES)
    ytr, yva = train.is_fake.to_numpy(), val.is_fake.to_numpy()
    print(f"[{tag}, design {design}] train {len(train):,}  val {len(val):,}  test {len(test):,}")
    timings["load"] = time.time() - t

    # ---- 1. the three blocks, computed once --------------------------------------------------------------
    t = time.time()
    svd = cl.SVDFeatures()
    parts = {s: {} for s in config.SPLIT_NAMES}
    parts["train"]["svd"] = svd.fit_transform(train.content)
    parts["val"]["svd"], parts["test"]["svd"] = svd.transform(val.content), svd.transform(test.content)
    for s, d in zip(config.SPLIT_NAMES, (train, val, test)):
        parts[s]["emb"] = cl.embedding_vectors(d.doc_id)
        parts[s]["lsh"] = cl.lsh_vectors(lsh, d.doc_id)
    timings["features"] = time.time() - t
    print(f"features: svd {cl.N_COMPONENTS} dims (explained variance {svd.explained_variance:.3f}), "
          f"emb {parts['train']['emb'].shape[1]}, lsh {parts['train']['lsh'].shape[1]}; {timings['features']:.0f}s")

    # ---- 2. every block subset x C on val ----------------------------------------------------------------
    t = time.time()
    combos = [cl.BLOCKS] if args.no_ablations else subsets(cl.BLOCKS)
    rows, fitted = [], {}
    for blocks in combos:
        name = "+".join(blocks)
        scaler = StandardScaler().fit(cl.stack(parts["train"], blocks))
        Ztr, Zva = (scaler.transform(cl.stack(parts[s], blocks)) for s in ("train", "val"))
        for c in (c_grid if name == FULL else C_GRID):
            lr = cl.fit_lr(Ztr, ytr, c)
            rows.append(dict(blocks=name, n_features=Ztr.shape[1], c=c, **scores(yva, lr.predict_proba(Zva)[:, 1])))
            if name == FULL:
                fitted[c] = (scaler, lr)
        best = max((r for r in rows if r["blocks"] == name), key=lambda r: r["roc_auc"])
        print(f"  {name:12s} best C = {best['c']:<5g} val ROC-AUC {best['roc_auc']:.4f}  F1 {best['f1']:.4f}")
    timings["tuning"] = time.time() - t
    tuning = pd.DataFrame(rows)

    full = tuning[tuning.blocks == FULL].sort_values(["roc_auc", "c"], ascending=[False, True]).iloc[0]   # ties: smallest C
    c = float(full.c)
    scaler, lr = fitted[c]
    print(f"\nChosen: C = {c:g} (max val ROC-AUC of the full model)")

    # ---- 3. predictions of the chosen full model: val + test (test never scored) -------------------------
    p = {s: lr.predict_proba(scaler.transform(cl.stack(parts[s], cl.BLOCKS)))[:, 1] for s in ("val", "test")}
    preds = pd.concat([pd.DataFrame({"doc_id": val.doc_id, "split": "val", "prob_fake": p["val"]}),
                       pd.DataFrame({"doc_id": test.doc_id, "split": "test", "prob_fake": p["test"]})])
    pred_file = save_predictions(preds, model=model_name, regime=args.regime)

    coef = pd.Series(lr.coef_[0], index=cl.feature_names(cl.BLOCKS, cl.N_COMPONENTS))
    block_of = coef.index.str.split("_").str[0].map(lambda b: b if b in ("svd", "emb") else "lsh")
    coef_table = pd.concat([
        pd.DataFrame({"feature": cl.LSH_COLUMNS, "weight": coef[cl.LSH_COLUMNS].round(4).to_numpy()}),
        pd.DataFrame({"feature": [f"||{b}|| (L2 norm of block weights)" for b in cl.BLOCKS],
                      "weight": [round(float(np.linalg.norm(coef[block_of == b])), 4) for b in cl.BLOCKS]}),
    ])

    best_per_subset = (tuning.sort_values(["roc_auc", "c"], ascending=[False, True]).groupby("blocks", sort=False).head(1)
                       .set_index("blocks"))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tuning.to_csv(REPORT_DIR / f"{tag}_tuning.csv", index=False)
    coef_table.to_csv(REPORT_DIR / f"{tag}_coefficients.csv", index=False)
    summary = {
        "regime": args.regime, "seed": args.seed, "design": design, "c": c, "blocks": list(cl.BLOCKS),
        "n_features": int(full.n_features), "svd_components": cl.N_COMPONENTS,
        "svd_explained_variance": round(svd.explained_variance, 4),
        "selection": "max val ROC-AUC (4 decimals) of the full model on this split's own val, ties: smallest C" if design == "compare"
                     else f"C fixed from {DESIGN_REGIME}_summary.json",
        "grid": {"c": list(c_grid)},
        "val": scores(yva, p["val"]),
        "ablations_val_best_c": {b: {"c": float(r.c), **{m: float(r[m]) for m in METRICS}}
                                 for b, r in best_per_subset.iterrows()},
        "n": {"train": len(train), "val": len(val), "test": len(test)},
        "seconds": {k: round(v, 1) for k, v in timings.items()},
    }
    (REPORT_DIR / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\nBest C per block subset (val):")
    print(best_per_subset[["c", *METRICS]].to_string())
    print(f"\nLSH weights (standardised): {dict(zip(cl.LSH_COLUMNS, coef[cl.LSH_COLUMNS].round(3)))}")
    print(f"\nWrote {pred_file.relative_to(config.PROJECT_ROOT)}, reports/combined_lr/{tag}_*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
