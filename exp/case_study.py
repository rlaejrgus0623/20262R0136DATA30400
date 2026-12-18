"""Case-study sheet for the report, built ON YOUR OWN COMPUTER from holdout_ranks.csv
(written by exp/baselines_cpu.py with --methods bm25 pretrained).

It picks real holdout queries of three kinds and prints, for each, the five reviews, the gold
product's title and each method's wrong first choice, plus the evidence a reader needs to explain
the outcome: rare words the reviews share with each title, and numbers/units/colours in the reviews.
  lexical  BM25 ranks the gold product first, dense retrieval misses it (rank > 10)
  dense    dense retrieval ranks it first, BM25 misses it
  both     both methods miss it (rank > 10)

The sheet contains review text. Read it yourself and write the case study in your own words; do not
paste it into ChatGPT, Claude or any other LLM service (course rule: review text, summaries or
rewritten versions must not be sent to external LLMs).

python exp/case_study.py --data data --ranks baselines/holdout_ranks.csv --out baselines/cases.txt --n 3
"""
import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ranking import clean, metadata  # noqa: E402

WORD = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
NUM = re.compile(r"\b\d+(?:\.\d+)?\s?(?:oz|ounce|ounces|lb|lbs|pound|pounds|ml|l|liter|g|kg|inch|inches|in|ft|"
                 r"feet|cm|mm|pack|pk|count|ct|pcs|pieces|qt|gallon|gal|w|watt|v|volt|mah|gb|tb)?\b")
COLOURS = {"black", "white", "red", "blue", "green", "yellow", "pink", "purple", "orange", "brown", "grey",
           "gray", "silver", "gold", "beige", "navy", "clear", "ivory", "teal", "tan", "khaki", "cream"}


def words(text):
    return WORD.findall(str(text).lower())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--ranks", default="baselines/holdout_ranks.csv")
    p.add_argument("--out", default="baselines/cases.txt")
    p.add_argument("--n", type=int, default=3, help="queries per kind")
    p.add_argument("--dense", default="pretrained", help="dense method column in the ranks file")
    args = p.parse_args()
    data = Path(args.data)
    catalog = json.loads((data / "catalog.json").read_text(encoding="utf-8"))
    train = json.loads((data / "train_gold.json").read_text(encoding="utf-8"))
    title = {r["item_id"]: clean(r.get("title")) for r in catalog}
    fields = {r["item_id"]: " ".join(metadata(r)) for r in catalog}
    qrow = {r["query_id"]: r for r in train}
    df = Counter()
    for t in title.values():
        df.update(set(words(t)))
    n_docs = len(title)
    idf = lambda w: math.log((n_docs + 1) / (df.get(w, 0) + 1))

    rows = list(csv.DictReader(open(args.ranks, encoding="utf-8")))
    d = args.dense
    if f"rank_{d}" not in rows[0] or "rank_bm25" not in rows[0]:
        raise SystemExit(f"{args.ranks} needs rank_bm25 and rank_{d}: run baselines_cpu.py with both methods")
    R = lambda r, m: int(r[f"rank_{m}"])
    kinds = {
        "lexical (BM25 right, dense wrong)": [r for r in rows if R(r, "bm25") == 1 and R(r, d) > 10],
        "dense (dense right, BM25 wrong)": [r for r in rows if R(r, d) == 1 and R(r, "bm25") > 10],
        "both wrong": [r for r in rows if R(r, "bm25") > 10 and R(r, d) > 10],
    }
    lines = ["CASE-STUDY SHEET - contains review text. Do NOT paste into any LLM service.", ""]
    for name, cand in kinds.items():
        lines.append("=" * 100)
        lines.append(f"{name}: {len(cand)} of {len(rows)} real holdout queries")
        for r in cand[:args.n]:
            q = qrow[r["query_id"]]
            g = r["gold_item_id"]
            text = " ".join(str(x.get("text") or "") for x in q["reviews"])
            qw = Counter(words(text))
            lines += ["-" * 100, f"query {r['query_id']}   gold {g}   rank BM25 {R(r, 'bm25')}   rank {d} {R(r, d)}",
                      f"category: {q.get('category_path')}", f"GOLD title: {title.get(g)}"]
            for m in ("bm25", d):
                top1 = (r.get(f"top3_{m}") or "").split()[:1]
                if top1 and top1[0] != g:
                    lines.append(f"{m} top-1 (wrong): {title.get(top1[0])}")
            for label, item in [("gold", g)] + [(f"{m} top-1", (r.get(f"top3_{m}") or "").split()[0])
                                                for m in ("bm25", d) if (r.get(f"top3_{m}") or "").split()[:1]
                                                and (r.get(f"top3_{m}") or "").split()[0] != g]:
                shared = sorted({w for w in words(fields.get(item, "")) if w in qw and len(w) > 2},
                                key=lambda w: -idf(w))[:12]
                lines.append(f"  rare words shared by reviews and {label} text: {', '.join(shared)}")
            lines.append(f"  numbers/units in reviews: {', '.join(sorted({m.group(0) for m in NUM.finditer(text.lower())})[:15])}")
            lines.append(f"  colours in reviews: {', '.join(sorted(COLOURS & set(qw)))}")
            for i, rv in enumerate(q["reviews"], 1):
                t = " ".join(str(rv.get("text") or "").split())
                lines.append(f"  review {i} ({rv.get('rating')} stars): {t[:400]}{' ...' if len(t) > 400 else ''}")
        lines.append("")
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out} ({sum(len(v) for v in kinds.values())} candidate queries). "
          "It contains review text: read it yourself, do not paste it into an LLM.")


if __name__ == "__main__":
    main()
