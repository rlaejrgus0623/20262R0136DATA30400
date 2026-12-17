"""Does the test set have about the same number of queries in every category? (CPU, data only, no dump.)

Prints numbers only (no review text, no product names, no category names):
- n_c: training products per category (= training queries per category), its spread
- a review-text category classifier (TF-IDF + SGD, trained on the fit queries) and its accuracy on the
  holdout queries
- predicted query counts per category on holdout (where the truth is known: counts follow n_c) and on
  test, as argmax counts and summed probabilities; their spread and Spearman correlation with n_c.
  If the test set were drawn like the training set, test counts would track n_c as the holdout counts
  do; if it has about C queries per category, they would be flat and barely correlated with n_c.

python exp/category_check.py --data data --out cat_check.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "autoresearch"))
import bench  # noqa: E402


def spread(x):
    x = np.asarray(x, dtype=float)
    q = np.quantile(x, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    return {"n": int(len(x)), "mean": float(x.mean()), "std": float(x.std()), "cv": float(x.std() / max(x.mean(), 1e-9)),
            **{f"q{int(p * 100)}": float(v) for p, v in zip((0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0), q)}}


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="cat_check.json")
    args = p.parse_args()
    data = Path(args.data)
    train = json.loads((data / "train_gold.json").read_text(encoding="utf-8"))
    test = json.loads((data / "test_queries.json").read_text(encoding="utf-8"))
    fit, tune, hold = bench.splits(train)
    names = sorted({r["category_path"] for r in train})
    cid = {c: i for i, c in enumerate(names)}
    C = len(names)
    n_c = np.bincount([cid[r["category_path"]] for r in train], minlength=C)
    out = {"n_categories": C, "n_train": len(train), "n_test": len(test), "test_per_category_if_flat": len(test) / C,
           "n_c": spread(n_c), "n_c_top_level_categories": len({c.split(" > ")[0] for c in names})}
    out["n_c_hist"] = {f"<={b}": int((n_c <= b).sum()) for b in (5, 10, 20, 35, 50, 100, 190, 500, 10**9)}

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import SGDClassifier

    text = lambda r: " ".join(str(x.get("text") or "") for x in r["reviews"])
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=300_000,
                          stop_words="english", dtype=np.float32)
    Xf = vec.fit_transform([text(r) for r in fit])
    yf = np.array([cid[r["category_path"]] for r in fit])
    clf = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=30, tol=1e-4, n_jobs=-1, random_state=42).fit(Xf, yf)

    def probs(rows):
        P = np.zeros((len(rows), C))
        P[:, clf.classes_] = clf.predict_proba(vec.transform([text(r) for r in rows]))
        return P

    Ph, Pt = probs(hold), probs(test)
    yh = np.array([cid[r["category_path"]] for r in hold])
    out["clf_holdout_top1_acc"] = float((Ph.argmax(1) == yh).mean())
    out["clf_holdout_top5_acc"] = float((np.argsort(-Ph, 1)[:, :5] == yh[:, None]).any(1).mean())
    true_h = np.bincount(yh, minlength=C)
    for name, P, rows in (("holdout", Ph, hold), ("test", Pt, test)):
        arg = np.bincount(P.argmax(1), minlength=C).astype(float)
        soft = P.sum(0)
        scale = len(train) / len(rows)
        out[f"{name}.argmax_count"] = spread(arg)
        out[f"{name}.soft_count"] = spread(soft)
        out[f"{name}.spearman_argmax_vs_n_c"] = spearman(arg, n_c)
        out[f"{name}.spearman_soft_vs_n_c"] = spearman(soft, n_c)
        # predicted count relative to the n_c-proportional expectation (1 = drawn like training)
        ratio = soft * scale / np.maximum(n_c, 1)
        out[f"{name}.soft_over_expected"] = spread(ratio)
        for lo, hi in ((0, 20), (20, 35), (35, 60), (60, 100), (100, 190), (190, 10**9)):
            sel = (n_c > lo) & (n_c <= hi)
            if sel.any():
                out[f"{name}.mean_soft_count.n_c_{lo}_{hi}"] = float(soft[sel].mean())
                out[f"{name}.n_categories.n_c_{lo}_{hi}"] = int(sel.sum())
    out["holdout.true_count"] = spread(true_h)
    out["holdout.spearman_true_vs_n_c"] = spearman(true_h, n_c)
    out["holdout.spearman_soft_vs_true"] = spearman(Ph.sum(0), true_h)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
