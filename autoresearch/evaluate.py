"""LOCKED scorer for the autoresearch harness (do not edit during research).

    python autoresearch/evaluate.py --data DATA --preds PREDS --store STORE --id RUN_ID \
        [--compare-to INCUMBENT_ID] --out metrics.json

PREDS holds one file per benchmark part (see bench.py): real.npz, seen.npz, unseen.npz, each with
  query_ids  (n,)     holdout query IDs, every holdout query exactly once
  top10      (n, 10)  product IDs (strings), ten different catalog products per query
and manifest.json written by the pipeline from bench.manifest(). Gold products are read here from
train_gold.json; the experiment's own metrics are never trusted. Output: only numbers.

Per-query hits are stored in STORE/<id>.npz so a later run can be compared with the incumbent on the
same queries: paired difference, one-sided bootstrap p-value for "J did not improve", and queries
won/lost per part.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402  (the pinned copy next to this file)

ERRORS = {"missing_part": 1, "query_ids": 2, "rows": 3, "manifest": 4, "unknown_items": 5,
          "compare_missing": 6}


def load_part(path, gold, catalog_ids):
    with np.load(path, allow_pickle=False) as part:
        qids = [str(q) for q in part["query_ids"]]
        top = np.asarray(part["top10"]).astype(str)
    if sorted(qids) != sorted(gold) or len(set(qids)) != len(qids):
        raise ValueError("query_ids")
    if top.ndim != 2 or top.shape != (len(qids), 10) or any(len(set(r)) != 10 for r in top):
        raise ValueError("rows")
    if catalog_ids is not None and not set(top.ravel()) <= catalog_ids:
        raise ValueError("unknown_items")
    pos = {q: i for i, q in enumerate(qids)}
    order = [pos[q] for q in gold]          # align to the benchmark's query order
    top = top[order]
    target = np.asarray(list(gold.values()))
    return (top == target[:, None]).any(axis=1)


def paired(cand, base, B=2000):
    d = bench.J(cand["real"].astype(float), cand["seen"].astype(float)) - \
        bench.J(base["real"].astype(float), base["seen"].astype(float))
    idx = np.random.default_rng(0).integers(0, len(d), size=(B, len(d)))
    boot = d[idx].mean(axis=1)
    out = {"dJ": float(d.mean()), "dJ_se": float(boot.std()), "p_not_better": float((boot <= 0).mean())}
    for k in bench.PARTS:
        w, l = int((cand[k] & ~base[k]).sum()), int((~cand[k] & base[k]).sum())
        n, low = w + l, min(w, l)
        p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(low + 1)) / 2 ** n)
        out.update({f"d_{k}": float(cand[k].mean() - base[k].mean()), f"won_{k}": w, f"lost_{k}": l,
                    f"p_sign_{k}": p})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--compare-to", default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    metrics = {"valid": 0, "bench_version": bench.VERSION}
    try:
        train = json.loads((args.data / "train_gold.json").read_text(encoding="utf-8"))
        catalog_path = args.data / "catalog.json"
        catalog_ids = ({r["item_id"] for r in json.loads(catalog_path.read_text(encoding="utf-8"))}
                       if catalog_path.exists() else None)
        hold = bench.splits(train)[2]
        gold = {r["query_id"]: r["item_id"] for r in hold}
        man = json.loads((args.preds / "manifest.json").read_text())
        if man.get("sha256") != bench.manifest(hold)["sha256"]:
            raise ValueError("manifest")
        hits = {}
        for k in bench.PARTS:
            if not (args.preds / f"{k}.npz").exists():
                raise ValueError("missing_part")
            hits[k] = load_part(args.preds / f"{k}.npz", gold, catalog_ids)
        metrics.update({"valid": 1, "n_holdout": len(gold), "J": bench.J(hits["real"].mean(), hits["seen"].mean())})
        metrics.update({f"r10_{k}": float(v.mean()) for k, v in hits.items()})
        args.store.mkdir(parents=True, exist_ok=True)
        np.savez(args.store / f"{args.id}.npz", **hits)
        if args.compare_to:
            path = args.store / f"{args.compare_to}.npz"
            if not path.exists():
                raise ValueError("compare_missing")
            with np.load(path) as b:
                metrics.update(paired(hits, {k: b[k] for k in bench.PARTS}))
    except (ValueError, KeyError, OSError) as error:
        metrics["error_code"] = ERRORS.get(str(error), 99)
    args.out.write_text(json.dumps(metrics, allow_nan=False))
    print(json.dumps(metrics, allow_nan=False))


if __name__ == "__main__":
    main()
