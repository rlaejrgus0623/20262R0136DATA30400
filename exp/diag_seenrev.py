"""Diagnostics for the seenrev validation/test mismatch (runs 031/032: holdout J +1.17 pt, Kaggle -0.56 pt).
Runs on the data machine through the worker; writes only numbers to $AR_OUT/aux.json.

1. Prediction comparison against the incumbent (012) on test and on the three holdout parts:
   top-1 / top-10 training-product share, top-10 overlap, training products leaving / entering the top 10,
   and the mean rank change of training products that were in the incumbent's top 10.
2. Review-count detectability: a gradient-boosted classifier sees only seenrev features of (query, candidate)
   pairs and must tell 5-review queries from 3-review queries; ROC-AUC by query-grouped 5-fold CV.
   "controlled": the same holdout queries in both forms against the same training-product candidates
   (the incumbent's real + unseen top 10), so only the number of reviews differs.
   "pipeline": each form with its own candidates, as the final stage saw them.
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ranking import SEENREV_NAMES, SeenReviewMatcher, clean, reviews  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "autoresearch"))
import bench  # noqa: E402

out_dir = Path(os.environ["AR_OUT"])
runs = out_dir.parent
data = Path(os.environ.get("AR_DATA", "data"))
BASE, OTHERS = "012", ("031", "032", "015")
aux = {}

train = json.loads((data / "train_gold.json").read_text())
fit, tune, hold = bench.splits(train)
fit_items = {r["item_id"] for r in fit}
hold_items = {r["item_id"] for r in hold}
train_items = {r["item_id"] for r in train}
known_of = {"test": train_items, "real": fit_items, "unseen": fit_items, "seen": fit_items | hold_items}


def load_test(rid):
    p = runs / rid / "test_final.csv"
    if not p.exists():
        return None
    with open(p, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))[1:]
    return {r[0]: r[1:11] for r in rows if r}


def load_part(rid, part):
    p = runs / rid / "preds" / f"{part}.npz"
    if not p.exists():
        return None
    with np.load(p, allow_pickle=False) as z:
        return {str(q): [str(x) for x in t] for q, t in zip(z["query_ids"], z["top10"])}


def compare(base, other, known):
    qs = sorted(set(base) & set(other))
    top1_b = np.mean([base[q][0] in known for q in qs])
    top1_o = np.mean([other[q][0] in known for q in qs])
    top10_b = np.mean([sum(x in known for x in base[q]) / 10 for q in qs])
    top10_o = np.mean([sum(x in known for x in other[q]) / 10 for q in qs])
    overlap = np.mean([len(set(base[q]) & set(other[q])) / 10 for q in qs])
    same1 = np.mean([base[q][0] == other[q][0] for q in qs])
    removed = [len({x for x in base[q] if x in known} - set(other[q])) for q in qs]
    added = [len({x for x in other[q] if x in known} - set(base[q])) for q in qs]
    removed_u = [len({x for x in base[q] if x not in known} - set(other[q])) for q in qs]
    added_u = [len({x for x in other[q] if x not in known} - set(base[q])) for q in qs]
    shift_k, shift_u = [], []
    for q in qs:
        pos = {x: i for i, x in enumerate(other[q])}
        for i, x in enumerate(base[q]):
            (shift_k if x in known else shift_u).append(pos.get(x, 10) - i)
    top1_lost = np.mean([base[q][0] in known and other[q][0] not in known for q in qs])
    top1_gain = np.mean([base[q][0] not in known and other[q][0] in known for q in qs])
    return {"n": len(qs), "top1_train_base": round(top1_b, 4), "top1_train": round(top1_o, 4),
            "top10_train_base": round(top10_b, 4), "top10_train": round(top10_o, 4),
            "top10_overlap": round(overlap, 4), "top1_same": round(same1, 4),
            "train_removed_mean": round(float(np.mean(removed)), 4), "train_added_mean": round(float(np.mean(added)), 4),
            "other_removed_mean": round(float(np.mean(removed_u)), 4), "other_added_mean": round(float(np.mean(added_u)), 4),
            "train_rank_shift": round(float(np.mean(shift_k)), 4) if shift_k else 0.0,
            "other_rank_shift": round(float(np.mean(shift_u)), 4) if shift_u else 0.0,
            "top1_train_to_other": round(float(top1_lost), 4), "top1_other_to_train": round(float(top1_gain), 4)}


# ---- 1. prediction comparison
base_t = load_test(BASE)
for rid in OTHERS:
    t = load_test(rid)
    if base_t is not None and t is not None:
        aux[f"test.{rid}"] = compare(base_t, t, train_items)
    for part in ("real", "seen", "unseen"):
        b, o = load_part(BASE, part), load_part(rid, part)
        if b is not None and o is not None:
            aux[f"{part}.{rid}"] = compare(b, o, known_of[part])
# gold-in-top10 of training products in the seen part: does 031 drop correct training-product golds?
gold_hold = {r["query_id"]: r["item_id"] for r in hold} if hold and "query_id" in hold[0] else None
if gold_hold:
    for rid in ("031", "032"):
        b, o = load_part(BASE, "seen"), load_part(rid, "seen")
        if b and o:
            qs = [q for q in b if q in o and q in gold_hold]
            aux[f"seen_gold.{rid}"] = {
                "gold_top1_base": round(float(np.mean([b[q][0] == gold_hold[q] for q in qs])), 4),
                "gold_top1": round(float(np.mean([o[q][0] == gold_hold[q] for q in qs])), 4),
                "gold_top10_base": round(float(np.mean([gold_hold[q] in b[q] for q in qs])), 4),
                "gold_top10": round(float(np.mean([gold_hold[q] in o[q] for q in qs])), 4)}

# ---- 2. review-count detectability from seenrev features only
try:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    catalog = json.loads((data / "catalog.json").read_text())
    ids = [row["item_id"] for row in catalog]
    idx = {i: n for n, i in enumerate(ids)}
    fit_idx = np.array([idx[r["item_id"]] for r in fit])
    matcher = SeenReviewMatcher([[clean(r["text"]) for r in row["reviews"]] for row in fit])
    ref = matcher.references(fit_idx, [row["reviews"] for row in fit])
    real_top, unseen_top = load_part(BASE, "real"), load_part(BASE, "unseen")
    qid = lambda row: row.get("query_id")
    rows = [r for r in hold if real_top and qid(r) in real_top and qid(r) in unseen_top]

    def cand(lists):
        out = []
        for lst in lists:
            seen_ = []
            for x in lst:
                if x in fit_items and x not in seen_:
                    seen_.append(x)
            out.append(seen_)
        k = max(1, max(len(c) for c in out))
        arr = np.full((len(out), k), -1, dtype=np.int64)
        for i, c in enumerate(out):
            arr[i, :len(c)] = [idx[x] for x in c]
        return arr

    g5 = [reviews(r) for r in rows]
    g3 = [reviews({"reviews": r["reviews"][:3]}) for r in rows]
    groups_q = np.array([hash(r["item_id"]) % (2 ** 31) for r in rows])
    settings = {
        "controlled": (cand([real_top[qid(r)] + unseen_top[qid(r)] for r in rows]),) * 2,
        "pipeline": (cand([real_top[qid(r)] for r in rows]), cand([unseen_top[qid(r)] for r in rows])),
    }
    col_sets = {"all": [0, 1, 2, 3], "no_frac": [0, 1, 3], "frac": [2], "max": [0], "mean": [1]}
    for sname, (items5, items3) in settings.items():
        f5, f3 = matcher.features(g5, items5, ref), matcher.features(g3, items3, ref)
        X, y, grp = [], [], []
        for f, items, lab in ((f5, items5, 1), (f3, items3, 0)):
            for qi in range(len(rows)):
                for c in range(items.shape[1]):
                    if items[qi, c] >= 0:
                        X.append(f[qi, c]), y.append(lab), grp.append(groups_q[qi])
        X, y, grp = np.asarray(X), np.asarray(y), np.asarray(grp)
        aux[f"auc.{sname}.pairs"] = int(len(y))
        aux[f"auc.{sname}.nonzero_share5"] = round(float((X[y == 1, 0] > 0).mean()), 4)
        aux[f"auc.{sname}.nonzero_share3"] = round(float((X[y == 0, 0] > 0).mean()), 4)
        for j, name in enumerate(SEENREV_NAMES):
            aux[f"auc.{sname}.mean5.{name}"] = round(float(X[y == 1, j].mean()), 4)
            aux[f"auc.{sname}.mean3.{name}"] = round(float(X[y == 0, j].mean()), 4)
        for cname, cols in col_sets.items():
            pred = np.zeros(len(y))
            for tr, te in GroupKFold(5).split(X, y, grp):
                m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=42)
                m.fit(X[tr][:, cols], y[tr])
                pred[te] = m.predict_proba(X[te][:, cols])[:, 1]
            aux[f"auc.{sname}.{cname}"] = round(float(roc_auc_score(y, pred)), 4)
            nz = X[:, 0] > 0
            if nz.sum() > 100 and len(set(y[nz])) == 2:
                aux[f"auc.{sname}.{cname}.nonzero"] = round(float(roc_auc_score(y[nz], pred[nz])), 4)
except Exception as exc:  # report the failure as a number, never as text
    aux["auc_failed"] = 1
    aux["auc_failed_type"] = sum(map(ord, type(exc).__name__)) % 1000

(out_dir / "aux.json").write_text(json.dumps(aux))
print("diagnostics written:", len(aux), "groups")
