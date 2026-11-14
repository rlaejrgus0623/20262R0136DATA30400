"""Train an E5 bi-encoder and retrieve ten products per review group."""
import argparse
import csv
import html
import json
import os
import random
import re
import resource
import shutil
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from threadpoolctl import threadpool_limits
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

SEED = 42
# Training-data provenance (Honor Code: no models fine-tuned on Amazon product data)
# - facebook/contriever-msmarco: BERT-base -> unsupervised contrastive on English Wikipedia + CCNet
#   -> fine-tuned on MS MARCO (Izacard et al., 2021, arXiv:2112.09118). Default: clearest provenance.
#   "refs/pr/2" is the safetensors conversion of the official weights by Hugging Face's SFconvertbot
#   (main only has pytorch_model.bin, which transformers>=4.50 refuses to load with torch<2.6).
# - intfloat/e5-small-v2: CCPairs (Reddit, StackExchange, Wikipedia, S2ORC, Common Crawl, news, ...)
#   -> MS MARCO, NQ, NLI (Wang et al., 2022, arXiv:2212.03533).
MODEL_PRESETS = {
    "facebook/contriever-msmarco": {"revision": "refs/pr/2", "query_prefix": "", "passage_prefix": ""},
    "intfloat/e5-small-v2": {"revision": "ffb93f3bd4047442299a41ebb6fa998a38507c52",
                             "query_prefix": "query:", "passage_prefix": "passage: "},
    "intfloat/e5-base-v2": {"revision": None, "query_prefix": "query:", "passage_prefix": "passage: "},
}
BASE_MODEL = "facebook/contriever-msmarco"


def preset(model_name):
    return MODEL_PRESETS.get(model_name, {"revision": None, "query_prefix": "", "passage_prefix": ""})
METHODS = ("bm25", "character", "pretrained", "finetuned", "hybrid")


def clean(value):
    if isinstance(value, list):
        value = " ".join(map(str, value))
    value = re.sub(r"<[^>]+>", " ", html.unescape(str(value or "")))
    return " ".join(value.split())


def reviews(row):
    return list(dict.fromkeys(clean(review["text"]) for review in row["reviews"]))


def metadata(row):
    return [clean(row.get(field)) for field in ("title", "store", "features", "description")]


def top(scores, count):
    # .copy(): a slice is a view that keeps the whole argsort array (50k ints) alive.
    # Kept per test query x 5 methods this grew to ~40 GB and crashed the 30 GB instance.
    return np.argsort(-scores, kind="stable")[:count].copy()


class LexicalIndex:
    def __init__(self, fields, k1=8.0, b=1.0):
        long_text = [" ".join([t] * 3 + [s] * 2 + [f, d]) for t, s, f, d in fields]
        self.words = CountVectorizer(ngram_range=(1, 2), min_df=2,
                                     max_features=180000, dtype=np.float32)
        counts = self.words.fit_transform(long_text).tocsr()
        df = np.asarray(counts.getnnz(axis=0))
        idf = np.log1p((counts.shape[0] - df + 0.5) / (df + 0.5))
        length = np.asarray(counts.sum(axis=1)).ravel()
        # k1/b tuned on a 2,000-query split: (1.2, 0.75) R@10 0.294 -> (8.0, 1.0) 0.453
        norm = k1 * ((1 - b) + b * length / max(length.mean(), 1))
        rows = np.repeat(np.arange(len(length)), np.diff(counts.indptr))
        counts.data *= (k1 + 1) * idf[counts.indices] / (counts.data + norm[rows])
        self.bm25 = counts.T.tocsr()

        self.chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                    min_df=2, max_features=120000,
                                    sublinear_tf=True, dtype=np.float32)
        self.char_index = self.chars.fit_transform(
            [f"{t} {s}" for t, s, _, _ in fields]
        ).T.tocsr()

    def word_scores(self, texts):
        queries = self.words.transform(texts)
        queries.data = 1 + np.log(queries.data)
        return (queries @ self.bm25).toarray()

    def char_scores(self, texts):
        return (self.chars.transform(texts) @ self.char_index).toarray()


def tokenize_reviews(tokenizer, groups, max_length, query_prefix=""):
    """Share the token budget across reviews so each nonempty review contributes."""
    prefix = tokenizer.encode(query_prefix, add_special_tokens=False) if query_prefix else []
    special = tokenizer.num_special_tokens_to_add(pair=False)
    encoded = []
    for start in range(0, len(groups), 256):
        block = groups[start:start + 256]
        flat = [review for group in block for review in group]
        tokens = iter(tokenizer(flat, add_special_tokens=False, truncation=True,
                                max_length=max_length)["input_ids"])
        for group in block:
            parts = [next(tokens) for _ in group]
            parts = [part for part in parts if part]
            separator = tokenizer.sep_token_id
            budget = max_length - special - len(prefix) - max(len(parts) - 1, 0)
            lengths = [0] * len(parts)
            shortest_first = sorted(range(len(parts)), key=lambda index: len(parts[index]))
            for allocated, index in enumerate(shortest_first):
                share = budget // (len(parts) - allocated)
                lengths[index] = min(share, len(parts[index]))
                budget -= lengths[index]
            sequence = list(prefix)
            for index, (part, length) in enumerate(zip(parts, lengths)):
                if index:
                    sequence.append(separator)
                sequence.extend(part[:length])
            encoded.append(tokenizer.build_inputs_with_special_tokens(sequence))
    return encoded


def tokenize_products(tokenizer, fields, max_length, passage_prefix=""):
    encoded = []
    for start in range(0, len(fields), 256):
        texts = [passage_prefix + " ".join(parts) for parts in fields[start:start + 256]]
        encoded.extend(tokenizer(texts, truncation=True, max_length=max_length)["input_ids"])
    return encoded


def embed(model, tokenizer, token_ids, device):
    batch = tokenizer.pad({"input_ids": token_ids}, padding=True, return_tensors="pt")
    batch = {name: tensor.to(device) for name, tensor in batch.items()}
    with torch.autocast(device.type, dtype=torch.bfloat16,
                        enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
        hidden = model(**batch).last_hidden_state.float()
    mask = batch["attention_mask"].unsqueeze(-1)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    return F.normalize(pooled, dim=-1)


@torch.inference_mode()
def encode(model, tokenizer, tokens, args, device, label):
    # Optional on-disk cache (only used with --cache-dir, i.e. prediction runs): if ranking
    # crashes, a rerun skips the slow GPU encoding. Delete the folder after changing the model.
    cache = None
    if getattr(args, "cache_dir", None):
        cache = args.cache_dir / (re.sub(r"[^A-Za-z0-9]+", "_", label) + ".pt")
        if cache.exists():
            print(f"Loaded cached embeddings: {cache.name}", flush=True)
            return torch.load(cache)
    model.eval()
    batches = []
    for start in range(0, len(tokens), args.encode_batch):
        if start == 0 or start % (args.encode_batch * 200) == 0:
            print(f"Encoding {label}: {start}/{len(tokens)}", flush=True)
        batches.append(embed(model, tokenizer, tokens[start:start + args.encode_batch], device).cpu())
    result = torch.cat(batches)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(result, cache)
    return result


def mine_negatives(lexical, text, gold, count=8):
    result = []
    for start in range(0, len(text), 32):
        block = lexical.word_scores(text[start:start + 32])
        for scores, correct in zip(block, gold[start:start + 32]):
            scores[correct] = -np.inf
            result.append(top(scores, min(count, len(scores) - 1)))
    return result


def train_epoch(model, tokenizer, query_tokens, product_tokens, gold, negatives,
                optimizer, args, device, rng, epoch, scheduler=None):
    model.train()
    order = rng.permutation(len(gold))
    total_loss = 0.0
    for step, start in enumerate(range(0, len(order), args.train_batch), 1):
        rows = order[start:start + args.train_batch]
        positives = gold[rows]
        hard = [rng.choice(negatives[row]) for row in rows]
        # Each product has one column. A repeated positive maps to the same target.
        candidates = np.unique(np.r_[positives, hard])
        targets = torch.as_tensor(np.searchsorted(candidates, positives), device=device)
        q = embed(model, tokenizer, [query_tokens[i] for i in rows], device)
        p = embed(model, tokenizer, [product_tokens[i] for i in candidates], device)
        loss = F.cross_entropy(q @ p.T / 0.02, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += float(loss.detach())
        if step % 100 == 0 or start + len(rows) == len(order):
            print(f"Epoch {epoch}, {start + len(rows)}/{len(order)}, loss={total_loss / step:.4f}",
                  flush=True)


def make_scheduler(optimizer, rows, args, epochs):
    steps = epochs * ((rows + args.train_batch - 1) // args.train_batch)
    return get_linear_schedule_with_warmup(optimizer, int(0.06 * steps), steps)


def fuse(rankings, weights, size):
    score = np.zeros(size, dtype=np.float32)
    for order, weight in zip(rankings, weights):
        score[order] += weight / (60 + np.arange(1, len(order) + 1))
    return top(score, 10)


def rank_queries(lexical, texts, base_queries, base_docs, tuned_queries, tuned_docs, device,
                 checkpoint=None, chunk=2000):
    """Rank queries with every method. With `checkpoint` (a folder), results are saved every
    `chunk` queries and finished chunks are reused, so an interrupted run resumes where it stopped."""
    results = {name: [] for name in METHODS}
    base_docs = base_docs.to(device)
    tuned_docs = tuned_docs.to(device)
    pool = min(100, len(base_docs))
    began = time.time()
    if checkpoint is not None:
        checkpoint.mkdir(parents=True, exist_ok=True)
    for c_start in range(0, len(texts), chunk):
        c_stop = min(c_start + chunk, len(texts))
        saved = checkpoint / f"chunk_{c_start:06d}_{c_stop:06d}.npz" if checkpoint else None
        if saved is not None and saved.exists():
            part = np.load(saved)
            for name in METHODS:
                results[name].extend(part[name])
            print(f"Ranking {c_stop}/{len(texts)}: loaded saved chunk", flush=True)
            continue
        part = {name: [] for name in METHODS}
        for start in range(c_start, c_stop, 32):
            stop = min(start + 32, c_stop)
            block = texts[start:stop]
            scores = (
                lexical.word_scores(block),
                lexical.char_scores(block),
                (base_queries[start:stop].to(device) @ base_docs.T).cpu().numpy(),
                (tuned_queries[start:stop].to(device) @ tuned_docs.T).cpu().numpy(),
            )
            for row in zip(*scores):
                rankings = [top(channel, pool) for channel in row]
                for name, order in zip(METHODS[:4], rankings):
                    part[name].append(order[:10])
                part["hybrid"].append(fuse(rankings, (1.0, 0.5, 0.5, 1.5), len(base_docs)))
        if saved is not None:
            np.savez(saved, **{name: np.stack(rows) for name, rows in part.items()})
        for name in METHODS:
            results[name].extend(part[name])
        if len(texts) > 5000:
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
            print(f"Ranking {c_stop}/{len(texts)} ({time.time() - began:.0f}s, peak RAM {peak:.1f} GB)",
                  flush=True)
    return {name: np.stack(rows) for name, rows in results.items()}


def recall_at_10(predictions, gold):
    return {name: float(np.any(values == gold[:, None], axis=1).mean())
            for name, values in predictions.items()}


def save_csv(path, rows, rankings, item_ids):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["query_id", *(f"item_id_{i}" for i in range(1, 11))])
        for row, ranking in zip(rows, rankings, strict=True):
            writer.writerow([row["query_id"], *(item_ids[i] for i in ranking)])
    temporary.replace(path)


def split_training(train, rng):
    ids = sorted({row["item_id"] for row in train})
    if len(ids) < 3:
        raise ValueError("Training needs at least three different products.")
    order = rng.permutation(len(ids))
    hold_count = max(1, len(ids) // 10)
    hold = {ids[i] for i in order[:hold_count]}
    tune = {ids[i] for i in order[hold_count:2 * hold_count]}
    return (
        [row for row in train if row["item_id"] not in hold | tune],
        [row for row in train if row["item_id"] in tune],
        [row for row in train if row["item_id"] in hold],
    )


def run(args):
    rng = np.random.default_rng(SEED)
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    for path in ("/", str(args.output.resolve().parent)):
        total, used, free = shutil.disk_usage(path)
        print(f"Disk {path}: {free / 1e9:.1f} GB free of {total / 1e9:.1f} GB", flush=True)
    catalog, train, test = [
        json.loads((args.data / filename).read_text(encoding="utf-8"))
        for filename in ("catalog.json", "train_gold.json", "test_queries.json")
    ]
    if len(catalog) < 10 or not train or not test:
        raise ValueError("Expected at least 10 catalog products and nonempty train/test files.")
    item_ids = [row["item_id"] for row in catalog]
    lookup = {item_id: i for i, item_id in enumerate(item_ids)}
    if len(lookup) != len(catalog) or any(row["item_id"] not in lookup for row in train):
        raise ValueError("Check duplicate catalog IDs and missing training product IDs.")
    for rows in (train, test):
        if len({row["query_id"] for row in rows}) != len(rows) or any(
            len(row["reviews"]) != 5 for row in rows
        ):
            raise ValueError("Expected unique query IDs and five reviews per query.")

    fit, tune, hold = split_training(train, rng)
    if args.quick:
        fit, tune, hold, test = fit[:64], tune[:32], hold[:32], test[:20]
        # Keep gold products for the smoke queries plus a small catalog sample.
        required = {row["item_id"] for row in fit + tune + hold}
        catalog = [row for i, row in enumerate(catalog) if i < 128 or row["item_id"] in required]
        item_ids = [row["item_id"] for row in catalog]
        lookup = {item_id: i for i, item_id in enumerate(item_ids)}

    fields = [metadata(row) for row in catalog]
    print("Building BM25 and character TF-IDF indices...", flush=True)
    lexical = LexicalIndex(fields, args.bm25_k1, args.bm25_b)
    groups = [fit, tune, hold, test] if not args.validate_only else [fit, tune, hold]
    review_groups = [[reviews(row) for row in rows] for rows in groups]
    texts = [[" ".join(group) for group in group_list] for group_list in review_groups]
    gold_fit, gold_tune, gold_hold = [
        np.asarray([lookup[row["item_id"]] for row in rows], dtype=np.int64)
        for rows in (fit, tune, hold)
    ]
    negatives = mine_negatives(lexical, texts[0], gold_fit)

    print(f"Loading {args.model}...", flush=True)
    load_options = {"local_files_only": args.local_files_only, "trust_remote_code": False}
    cfg = preset(args.model)
    if cfg["revision"]:
        load_options["revision"] = cfg["revision"]
    tokenizer = AutoTokenizer.from_pretrained(args.model, **load_options)
    model = AutoModel.from_pretrained(args.model, use_safetensors=True, **load_options).to(device)
    product_tokens = tokenize_products(tokenizer, fields, args.product_length, cfg["passage_prefix"])
    query_tokens = [
        tokenize_reviews(tokenizer, group, args.query_length, cfg["query_prefix"])
        for group in review_groups
    ]
    base_docs = encode(model, tokenizer, product_tokens, args, device, "pretrained catalog")
    base_queries = [
        encode(model, tokenizer, tokens, args, device, f"pretrained {label}")
        for label, tokens in zip(("tune", "holdout", "test"), query_tokens[1:])
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "finetuned_model"
    holdout = None
    if args.fixed_epochs or args.predict_from:
        # Resume shortcut: reuse the epoch count and method chosen by an earlier tuning run
        # (read them from that run's log: "Holdout Recall@10 ... selected=...").
        best_epoch, selected, epoch_results = args.fixed_epochs, args.fixed_method, []
        print(f"Skipping tuning: epochs={best_epoch}, method={selected}", flush=True)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        scheduler = make_scheduler(optimizer, len(gold_fit), args, args.epochs)
        epoch_results = []
        best_score = -1.0
        for epoch in range(1, args.epochs + 1):
            train_epoch(model, tokenizer, query_tokens[0], product_tokens, gold_fit, negatives,
                        optimizer, args, device, rng, epoch, scheduler)
            tuned_docs = encode(model, tokenizer, product_tokens, args, device, f"catalog epoch {epoch}")
            tuned_tune = encode(model, tokenizer, query_tokens[1], args, device, f"tune epoch {epoch}")
            tuning = recall_at_10(rank_queries(
                lexical, texts[1], base_queries[0], base_docs, tuned_tune, tuned_docs, device
            ), gold_tune)
            epoch_results.append(tuning)
            # Pick an epoch using the finetuned branch even if BM25 wins overall.
            score = tuning["finetuned"]
            print(f"Epoch {epoch} tune Recall@10: {tuning}", flush=True)
            if score > best_score:
                best_score, best_epoch = score, epoch
                best_docs = tuned_docs
                model.save_pretrained(checkpoint, safe_serialization=True)
                tokenizer.save_pretrained(checkpoint)

        selected = max(METHODS, key=epoch_results[best_epoch - 1].get)
        del optimizer, model
        model = AutoModel.from_pretrained(checkpoint, local_files_only=True, use_safetensors=True).to(device)
        tuned_hold = encode(model, tokenizer, query_tokens[2], args, device, "finetuned holdout")
        holdout = recall_at_10(rank_queries(
            lexical, texts[2], base_queries[1], base_docs, tuned_hold, best_docs, device
        ), gold_hold)
        print(f"Holdout Recall@10: {holdout}; selected={selected}", flush=True)
    if not args.validate_only and args.full_train and not args.quick and not args.predict_from:
        # Settings (epoch count, method) are fixed by the tune split; now refit from the base
        # model on every labelled query. ~46% of test answers appear to be train products, so
        # products held out above would otherwise never get trained embeddings.
        print(f"Refitting on all {len(train)} training queries for {best_epoch} epoch(s)...", flush=True)
        del model
        torch.manual_seed(SEED)
        model = AutoModel.from_pretrained(args.model, use_safetensors=True, **load_options).to(device)
        all_rows = fit + tune + hold
        all_tokens = query_tokens[0] + query_tokens[1] + query_tokens[2]
        gold_all = np.asarray([lookup[row["item_id"]] for row in all_rows], dtype=np.int64)
        all_negatives = mine_negatives(lexical, texts[0] + texts[1] + texts[2], gold_all)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        scheduler = make_scheduler(optimizer, len(gold_all), args, best_epoch)
        for epoch in range(1, best_epoch + 1):
            train_epoch(model, tokenizer, all_tokens, product_tokens, gold_all, all_negatives,
                        optimizer, args, device, rng, epoch, scheduler)
            model.save_pretrained(args.output / "full_model", safe_serialization=True)
        del optimizer
        best_docs = encode(model, tokenizer, product_tokens, args, device, "full-train catalog")
        model.save_pretrained(args.output / "full_model", safe_serialization=True)
        tokenizer.save_pretrained(args.output / "full_model")
    if args.predict_from:  # prediction only, from an already trained (e.g. full-train) model
        del model
        model = AutoModel.from_pretrained(args.predict_from, local_files_only=True,
                                          use_safetensors=True).to(device)
        best_docs = encode(model, tokenizer, product_tokens, args, device, "loaded-model catalog")
    if not args.validate_only:
        tuned_test = encode(model, tokenizer, query_tokens[3], args, device, "finetuned test")
        predictions = rank_queries(
            lexical, texts[3], base_queries[2], base_docs, tuned_test, best_docs, device,
            checkpoint=(args.cache_dir / "rank_test") if args.cache_dir else None,
        )
        for name, rankings in predictions.items():
            filename = (
                f"SMOKE_{name}.csv" if args.quick else
                f"{args.student_id}_final.csv" if name == selected else f"ablation_{name}.csv"
            )
            save_csv(args.output / filename, test, rankings, item_ids)
            print(f"Saved {args.output / filename}", flush=True)
    metrics = {
        "model": args.model, "revision": load_options.get("revision"),
        "seed": SEED, "quick": args.quick,
        "best_epoch": best_epoch, "selected_method": selected,
        "full_train": bool(args.full_train and not args.quick and not args.validate_only),
        "bm25_k1": args.bm25_k1, "bm25_b": args.bm25_b, "train_batch": args.train_batch,
        "fit_rows": len(fit), "tune_rows": len(tune), "holdout_rows": len(hold),
        "tuning_recall_at_10_by_epoch": epoch_results, "holdout_recall_at_10": holdout,
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs_e5"))
    parser.add_argument("--student-id")
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train-batch", type=int, default=64,
                        help="Queries per step. Larger = more in-batch negatives. Lower it on OOM.")
    parser.add_argument("--encode-batch", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--query-length", type=int, default=320)
    parser.add_argument("--product-length", type=int, default=192)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--bm25-k1", type=float, default=8.0)
    parser.add_argument("--bm25-b", type=float, default=1.0)
    parser.add_argument("--no-full-train", dest="full_train", action="store_false",
                        help="Skip the final refit on all training queries.")
    parser.add_argument("--fixed-epochs", type=int, default=0,
                        help="Skip tuning and refit on all data for this many epochs (resume shortcut).")
    parser.add_argument("--predict-from", type=Path, default=None,
                        help="Skip all training; load this saved model (e.g. outputs_e5/full_model) and predict.")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="Cache embeddings here (use with --predict-from; delete if the model changes).")
    parser.add_argument("--fixed-method", choices=METHODS, default="hybrid",
                        help="Method whose CSV becomes <id>_final.csv when --fixed-epochs is used.")
    parser.add_argument("--quick", action="store_true", help="Small smoke test; never submit its CSVs.")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if not (args.student_id or args.quick or args.validate_only):
        parser.error("--student-id is required when generating a submission.")
    if min(args.epochs, args.train_batch, args.encode_batch, args.threads) < 1:
        parser.error("Epochs, batch sizes, and threads must be positive.")
    if not (32 <= args.query_length <= 512 and 16 <= args.product_length <= 512):
        parser.error("Use 32–512 review tokens and 16–512 product tokens.")
    if args.fixed_epochs and (not args.full_train or args.quick or args.validate_only):
        parser.error("--fixed-epochs needs the full-train refit (no --no-full-train/--quick/--validate-only).")
    if not 0 < args.learning_rate < 1:
        parser.error("--learning-rate must be between 0 and 1.")
    with threadpool_limits(limits=args.threads):
        run(args)


if __name__ == "__main__":
    main()
