"""Check a submission file before it is submitted, and optionally compare it with another one.

    python check_submission.py outputs_v10/<ID>_final.csv [--data data] [--compare outputs_v9/<ID>_final.csv]

Checks: header (query_id, item_id_1..item_id_10), one row per test query and no other rows, ten
different products per row, every product in the catalog. Exit code 1 if anything is wrong.
With --compare: how much the rankings changed (identical top-1, overlap of the top 10). Also shows
the share of top-1 picks that are training products (test gold: about 46% by the README estimate).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HEADER = ["query_id"] + [f"item_id_{i}" for i in range(1, 11)]


def read(path):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    return rows[0] if rows else [], rows[1:]


def check(path, test_ids, catalog_ids):
    header, rows = read(path)
    errors = []
    if header != HEADER:
        errors.append(f"header is {header[:3]}..., expected {HEADER[:3]}...{HEADER[-1]}")
    ids = [r[0] if r else "" for r in rows]
    if len(rows) != len(test_ids):
        errors.append(f"{len(rows)} rows, expected {len(test_ids)} (one per test query)")
    if len(set(ids)) != len(ids):
        errors.append(f"{len(ids) - len(set(ids))} duplicated query_id rows")
    missing, unknown = test_ids - set(ids), set(ids) - test_ids
    if missing:
        errors.append(f"{len(missing)} test queries missing, e.g. {sorted(missing)[:3]}")
    if unknown:
        errors.append(f"{len(unknown)} rows for unknown query_ids, e.g. {sorted(unknown)[:3]}")
    bad_len = [r[0] for r in rows if len(r) != 11 or any(not x for x in r[1:])]
    dup = [r[0] for r in rows if len(set(r[1:])) != len(r[1:])]
    not_cat = sorted({x for r in rows for x in r[1:] if x and x not in catalog_ids})
    if bad_len:
        errors.append(f"{len(bad_len)} rows without exactly 10 products, e.g. {bad_len[:3]}")
    if dup:
        errors.append(f"{len(dup)} rows repeat a product, e.g. {dup[:3]}")
    if not_cat:
        errors.append(f"{len(not_cat)} product IDs not in the catalog, e.g. {not_cat[:3]}")
    return rows, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("submission", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--compare", type=Path, default=None, help="Another submission to compare with.")
    args = parser.parse_args()

    test = json.loads((args.data / "test_queries.json").read_text(encoding="utf-8"))
    catalog = json.loads((args.data / "catalog.json").read_text(encoding="utf-8"))
    train = json.loads((args.data / "train_gold.json").read_text(encoding="utf-8"))
    test_ids = {row["query_id"] for row in test}
    catalog_ids = {row["item_id"] for row in catalog}
    train_items = {row["item_id"] for row in train}

    rows, errors = check(args.submission, test_ids, catalog_ids)
    print(f"{args.submission}: {len(rows)} rows")
    if errors:
        for e in errors:
            print(f"  ERROR: {e}")
        sys.exit(1)
    print("  OK: header, one row per test query, 10 different catalog products per row")
    top1_train = sum(r[1] in train_items for r in rows) / max(len(rows), 1)
    print(f"  top-1 picks that are training products: {top1_train:.1%}")

    if args.compare is not None:
        other, other_errors = check(args.compare, test_ids, catalog_ids)
        if other_errors:
            print(f"  (comparison file {args.compare} has problems: {other_errors[0]})")
        by_id = {r[0]: r[1:] for r in other if r}
        same_top1 = overlap = same_set = n = 0
        for r in rows:
            o = by_id.get(r[0])
            if o is None:
                continue
            n += 1
            same_top1 += r[1] == o[0]
            common = len(set(r[1:]) & set(o))
            overlap += common
            same_set += common == 10
        if n:
            print(f"  vs {args.compare}: identical top-1 {same_top1 / n:.1%}, mean top-10 overlap {overlap / n:.2f}/10, "
                  f"identical top-10 set {same_set / n:.1%} ({n} queries)")


if __name__ == "__main__":
    main()
