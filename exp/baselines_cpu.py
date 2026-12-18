"""Single-method baselines for the report's leaderboard table, on CPU (no GPU needed):

  bm25        BM25 over product title/store/features/description (k1 = 8, b = 1), as in the pipeline
  pretrained  facebook/contriever-msmarco without fine-tuning (cosine of mean-pooled embeddings)
  finetuned   the fine-tuned bi-encoder used for test predictions (outputs_v2/full_model from the
              Google Drive backup_models.zip), same encoding as the pipeline

Each method writes a Kaggle-format CSV of its own top 10 for the test queries. For bm25 and
pretrained it also prints holdout Recall@10 on real queries (expected 0.4745 and 0.412), a check that
the CSV matches the pipeline's channel. The finetuned full model was trained on every labelled query,
so its holdout number would be inflated and is not printed.

For the report's case studies it also writes holdout_ranks.csv (query id, gold product id and the gold
product's rank under each method, 101 = outside the top 100). Pick e.g. a query BM25 gets right and
dense retrieval misses, and the reverse, and read those queries' reviews yourself on this computer.

python exp/baselines_cpu.py --data data --out baselines --sid 2025320333 --methods bm25
python exp/baselines_cpu.py --data data --out baselines --sid 2025320333 --methods pretrained finetuned \
    --finetuned-dir outputs_v2/full_model

Encoding 50,000 products and 22,000 queries with a BERT-base model takes roughly 30-60 minutes per
dense method on a laptop CPU; bm25 takes a few minutes.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "autoresearch"))
import bench  # noqa: E402
from ranking import LexicalIndex, metadata, reviews, top  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save(path, rows, rankings, item_ids):
    import csv
    with open(path, "w", encoding="utf-8", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["query_id", *(f"item_id_{i}" for i in range(1, 11))])
        for row, ranking in zip(rows, rankings):
            w.writerow([row["query_id"], *(item_ids[i] for i in ranking)])
    log(f"wrote {path}")


def top10(score_fn, n_queries, block=256, k=10):
    out = []
    for s in range(0, n_queries, block):
        S = score_fn(s, min(s + block, n_queries))
        out += [top(row, k) for row in S]
    return np.array(out)


def recall(rank, gold):
    return float((rank[:, :10] == gold[:, None]).any(1).mean())


def gold_rank(rank, gold):
    """1-based rank of the gold product within the top 100, 101 when outside."""
    hit = rank == gold[:, None]
    return np.where(hit.any(1), hit.argmax(1) + 1, 101)


def save_ranks(out, hold, gold_h, item_ids, method, ranks, tops):
    """Holdout case list for the report's case studies: query id, gold product, gold rank per method.
    Stays on this computer; read the reviews of interesting queries yourself."""
    import csv
    path = out / "holdout_ranks.csv"
    table = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                table[r["query_id"]] = r
    for row, g, rk in zip(hold, gold_h, ranks):
        r = table.setdefault(row["query_id"], {"query_id": row["query_id"], "gold_item_id": item_ids[g]})
        r[f"rank_{method}"] = int(rk)
    for row, tp in zip(hold, tops):
        table[row["query_id"]][f"top3_{method}"] = " ".join(item_ids[i] for i in tp[:3])
    cols = ["query_id", "gold_item_id"] + sorted({k for r in table.values() for k in r
                                                  if k.startswith(("rank_", "top3_"))})
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(table.values())
    log(f"wrote {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="baselines")
    p.add_argument("--sid", required=True)
    p.add_argument("--methods", nargs="+", default=["bm25"], choices=["bm25", "pretrained", "finetuned"])
    p.add_argument("--finetuned-dir", default="outputs_v2/full_model")
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data)
    catalog, train, test = [json.loads((data / f).read_text(encoding="utf-8"))
                            for f in ("catalog.json", "train_gold.json", "test_queries.json")]
    item_ids = [r["item_id"] for r in catalog]
    lookup = {x: i for i, x in enumerate(item_ids)}
    _, _, hold = bench.splits(train)
    gold_h = np.array([lookup[r["item_id"]] for r in hold])
    fields = [metadata(r) for r in catalog]
    groups = {"hold": [reviews(r) for r in hold], "test": [reviews(r) for r in test]}
    rows = {"hold": hold, "test": test}
    result = {}

    if "bm25" in args.methods:
        log("building BM25 index...")
        lex = LexicalIndex(fields, 8.0, 1.0)
        for part in ("hold", "test"):
            texts = [" ".join(g) for g in groups[part]]
            rk = top10(lambda s, e: lex.word_scores(texts[s:e]), len(texts), k=100 if part == "hold" else 10)
            if part == "hold":
                result["bm25.holdout_real_r10"] = recall(rk, gold_h)
                save_ranks(out, hold, gold_h, item_ids, "bm25", gold_rank(rk, gold_h), rk)
                log(f"bm25 holdout real R@10 = {result['bm25.holdout_real_r10']:.4f} (pipeline: 0.4745)")
            else:
                save(out / f"{args.sid}_bm25.csv", test, rk, item_ids)

    dense = [m for m in args.methods if m != "bm25"]
    if dense:
        import torch
        import retrieval as R
        from transformers import AutoModel, AutoTokenizer

        device = torch.device("cpu")
        for m in dense:
            name = R.BASE_MODEL if m == "pretrained" else args.finetuned_dir
            opts = {"revision": R.preset(name)["revision"]} if m == "pretrained" and R.preset(name)["revision"] else {}
            log(f"{m}: loading {name}")
            tok = AutoTokenizer.from_pretrained(name, **opts)
            model = AutoModel.from_pretrained(name, **opts).to(device).eval()
            cfg = R.preset(R.BASE_MODEL)

            @torch.inference_mode()
            def enc(tokens, label):
                vecs = []
                for s in range(0, len(tokens), args.batch):
                    if s % (args.batch * 100) == 0:
                        log(f"{m}: encoding {label} {s}/{len(tokens)}")
                    vecs.append(R.embed(model, tok, tokens[s:s + args.batch], device))
                return torch.cat(vecs)

            docs = enc(R.tokenize_products(tok, fields, 192, cfg["passage_prefix"]), "products")
            parts = ("hold", "test") if m == "pretrained" else ("test",)
            for part in parts:
                q = enc(R.tokenize_reviews(tok, groups[part], 320, cfg["query_prefix"]), part)
                rk = top10(lambda s, e: (q[s:e] @ docs.T).numpy(), len(q), k=100 if part == "hold" else 10)
                if part == "hold":
                    result[f"{m}.holdout_real_r10"] = recall(rk, gold_h)
                    save_ranks(out, hold, gold_h, item_ids, m, gold_rank(rk, gold_h), rk)
                    log(f"{m} holdout real R@10 = {result[f'{m}.holdout_real_r10']:.4f} (pipeline: 0.412)")
                else:
                    save(out / f"{args.sid}_{m}.csv", test, rk, item_ids)
            del model, docs
    (out / "baselines.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
