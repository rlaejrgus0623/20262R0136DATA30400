"""Train a dense bi-encoder and retrieve ten products per review group.

v2: optional second training round with hard negatives mined by the trained model itself,
score-level fusion with weights tuned on the tune split, a category channel, and extra
Kaggle-only variants (train-review neighbours, dual-softmax assignment).
"""
import argparse
import csv
import json
import os
import random
import re
import shutil
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F
from transformers import (AutoModel, AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from ranking import (CategoryModel, LexicalIndex, build_pools, combine_rerank, dual_softmax,
                     gold_ranks, metadata, mine_negatives, rank_report, recall_at_10, reviews,
                     rrf_scores, top_candidates, top_items, tune_lambda, tune_weights,
                     weighted_scores)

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
# Reranker: cross-encoder trained on MS MARCO passage ranking only; its MiniLM base was distilled
# on general text (Wikipedia, BookCorpus, OpenWebText2, CC-News, Stories). No Amazon product data.
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
CHANNELS = ("bm25", "character", "pretrained", "finetuned", "category")
RRF_WEIGHTS = {"bm25": 1.0, "character": 0.5, "pretrained": 0.5, "finetuned": 1.5}  # v1 hybrid
METHODS = CHANNELS + ("rrf", "fused", "rerank")


def log(message):
    print(message, flush=True)


def preset(model_name):
    return MODEL_PRESETS.get(model_name, {"revision": None, "query_prefix": "", "passage_prefix": ""})


def slug(value):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_")[-60:]


# ----------------------------------------------------------------------------- tokens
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


# ----------------------------------------------------------------------------- encoder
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
def encode(model, tokenizer, tokens, args, device, label, cache=None):
    """`cache`: a .pt path. If it exists it is loaded instead of encoding; keys must change
    whenever the model changes (callers build them from the model's name/path)."""
    if cache is not None and cache.exists():
        log(f"Loaded cached embeddings: {cache.name}")
        return torch.load(cache)
    model.eval()
    batches = []
    for start in range(0, len(tokens), args.encode_batch):
        if start == 0 or start % (args.encode_batch * 200) == 0:
            log(f"Encoding {label}: {start}/{len(tokens)}")
        batches.append(embed(model, tokenizer, tokens[start:start + args.encode_batch], device).cpu())
    result = torch.cat(batches)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(result, cache)
    return result


def load_model(source, load_options, device, args):
    local = Path(str(source)).exists()
    options = {"local_files_only": True} if local else dict(load_options)
    model = AutoModel.from_pretrained(source, use_safetensors=True, **options).to(device)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


@torch.inference_mode()
def dense_scores(queries, docs_on_device, device):
    return (queries.to(device) @ docs_on_device.T).float().cpu().numpy()


@torch.inference_mode()
def dense_recall(queries, docs, gold, device):
    docs = docs.to(device)
    hits = 0
    for start in range(0, len(queries), 512):
        best = (queries[start:start + 512].to(device) @ docs.T).topk(10, dim=1).indices.cpu().numpy()
        hits += int((best == gold[start:start + 512, None]).any(axis=1).sum())
    return hits / max(len(queries), 1)


@torch.inference_mode()
def mine_model_negatives(queries, docs, gold, device, skip=2, depth=30):
    """Hard negatives from the encoder's own ranking. The first `skip` non-gold products are
    left out because near-identical listings (colour/size variants) are often there."""
    docs = docs.to(device)
    result = []
    for start in range(0, len(queries), 512):
        scores = queries[start:start + 512].to(device) @ docs.T
        rows = torch.arange(len(scores), device=device)
        scores[rows, torch.as_tensor(gold[start:start + 512], device=device)] = -torch.inf
        result.extend(scores.topk(depth, dim=1).indices[:, skip:].cpu().numpy())
    return result


# ----------------------------------------------------------------------------- training
def train_epoch(model, tokenizer, query_tokens, product_tokens, gold, negatives,
                optimizer, args, device, rng, epoch, scheduler=None):
    model.train()
    order = rng.permutation(len(gold))
    total_loss = 0.0
    k = args.hard_negatives
    for step, start in enumerate(range(0, len(order), args.train_batch), 1):
        rows = order[start:start + args.train_batch]
        positives = gold[rows]
        hard = np.concatenate([
            rng.choice(negatives[row], size=k, replace=len(negatives[row]) < k) for row in rows
        ])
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
            log(f"Epoch {epoch}, {start + len(rows)}/{len(order)}, loss={total_loss / step:.4f}")


def make_scheduler(optimizer, rows, args, epochs):
    steps = max(1, epochs * ((rows + args.train_batch - 1) // args.train_batch))
    return get_linear_schedule_with_warmup(optimizer, int(0.06 * steps), steps)


def build_negatives(lexical, texts, gold, model, tokenizer, tokens, product_tokens, args, device,
                    cache_tag):
    negatives = mine_negatives(lexical, texts, gold)
    if args.negatives == "model":
        cache = (args.cache_dir / f"mine_{cache_tag}") if args.cache_dir else None
        q = encode(model, tokenizer, tokens, args, device, "mining queries",
                   cache / "queries.pt" if cache else None)
        d = encode(model, tokenizer, product_tokens, args, device, "mining catalog",
                   cache / "catalog.pt" if cache else None)
        mined = mine_model_negatives(q, d, gold, device, args.mine_skip, args.mine_depth)
        negatives = [np.unique(np.r_[a, b]) for a, b in zip(negatives, mined)]
        log(f"Hard negatives: BM25 top-8 + model ranks {args.mine_skip}-{args.mine_depth} "
            f"({np.mean([len(n) for n in negatives]):.1f} per query)")
    return negatives


def train_epochs(model, tokenizer, tokens, product_tokens, gold, negatives, epochs, args, device,
                 rng, on_epoch_end=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = make_scheduler(optimizer, len(gold), args, epochs)
    for epoch in range(1, epochs + 1):
        train_epoch(model, tokenizer, tokens, product_tokens, gold, negatives,
                    optimizer, args, device, rng, epoch, scheduler)
        if on_epoch_end is not None:
            on_epoch_end(epoch)
    del optimizer


# ----------------------------------------------------------------------------- reranker
def budget_tokens(tokenizer, groups, max_length):
    """Review token ids (no special tokens) sharing `max_length` tokens across the reviews."""
    out, sep = [], tokenizer.sep_token_id
    for start in range(0, len(groups), 256):
        block = groups[start:start + 256]
        flat = [review for group in block for review in group]
        tokens = iter(tokenizer(flat, add_special_tokens=False, truncation=True,
                                max_length=max_length)["input_ids"])
        for group in block:
            parts = [part for part in (next(tokens) for _ in group) if part]
            budget = max_length - max(len(parts) - 1, 0)
            lengths = [0] * len(parts)
            for allocated, index in enumerate(sorted(range(len(parts)), key=lambda i: len(parts[i]))):
                lengths[index] = min(budget // (len(parts) - allocated), len(parts[index]))
                budget -= lengths[index]
            sequence = []
            for index, (part, length) in enumerate(zip(parts, lengths)):
                if index:
                    sequence.append(sep)
                sequence.extend(part[:length])
            out.append(sequence)
    return out


class Reranker:
    """Cross-encoder: reads [CLS] reviews [SEP] product [SEP] together and outputs one score."""

    def __init__(self, source, device, args):
        local = Path(str(source)).exists()
        options = {"local_files_only": True if local else args.local_files_only}
        self.tokenizer = AutoTokenizer.from_pretrained(source, **options)
        try:
            model = AutoModelForSequenceClassification.from_pretrained(
                source, num_labels=1, use_safetensors=True, **options)
        except (OSError, EnvironmentError) as error:
            if local:
                raise
            # Some repos keep only pytorch_model.bin on main (refused by transformers>=4.50 with
            # torch<2.6); Hugging Face's SFconvertbot PR holds the same weights as safetensors.
            log(f"No safetensors on main ({error.__class__.__name__}); trying the safetensors PR branch")
            model = None
            for revision in ("refs/pr/1", "refs/pr/2"):
                try:
                    model = AutoModelForSequenceClassification.from_pretrained(
                        source, num_labels=1, use_safetensors=True, revision=revision, **options)
                    log(f"Loaded {source} at {revision}")
                    break
                except (OSError, EnvironmentError):
                    continue
            if model is None:
                raise
        if args.rerank_grad_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model = model.to(device)
        self.device = device

    def products(self, fields, max_length):
        ids = []
        for start in range(0, len(fields), 512):
            texts = [" | ".join(part for part in parts if part) for parts in fields[start:start + 512]]
            ids.extend(self.tokenizer(texts, add_special_tokens=False, truncation=True,
                                      max_length=max_length)["input_ids"])
        return ids

    def logits(self, queries, products):
        cls, sep = self.tokenizer.cls_token_id, self.tokenizer.sep_token_id
        rows = [[cls] + q + [sep] + p + [sep] for q, p in zip(queries, products)]
        width = max(len(r) for r in rows)
        ids = np.zeros((len(rows), width), dtype=np.int64)
        mask = np.zeros_like(ids)
        types = np.zeros_like(ids)
        for i, (row, q) in enumerate(zip(rows, queries)):
            ids[i, :len(row)] = row
            mask[i, :len(row)] = 1
            types[i, len(q) + 2:len(row)] = 1
        batch = {"input_ids": torch.as_tensor(ids, device=self.device),
                 "attention_mask": torch.as_tensor(mask, device=self.device),
                 "token_type_ids": torch.as_tensor(types, device=self.device)}
        with torch.autocast(self.device.type, dtype=torch.bfloat16,
                            enabled=self.device.type == "cuda" and torch.cuda.is_bf16_supported()):
            return self.model(**batch).logits.float().reshape(-1)

    def save(self, path):
        self.model.save_pretrained(path, safe_serialization=True)
        self.tokenizer.save_pretrained(path)


@torch.inference_mode()
def rerank_scores(reranker, queries, products, items, batch=256, label=""):
    reranker.model.eval()
    out = np.full(items.shape, -np.inf, dtype=np.float32)
    rows, cols = np.nonzero(items >= 0)
    for start in range(0, len(rows), batch):
        r, c = rows[start:start + batch], cols[start:start + batch]
        out[r, c] = reranker.logits([queries[i] for i in r], [products[i] for i in items[r, c]]).cpu().numpy()
        if start % (batch * 200) == 0:
            log(f"Reranking {label}: {start}/{len(rows)} pairs")
    return out


def train_reranker(reranker, queries, products, gold, negatives, args, rng, on_epoch_end):
    group = args.rerank_group
    steps = args.rerank_epochs * ((len(gold) + args.rerank_batch - 1) // args.rerank_batch)
    optimizer = torch.optim.AdamW(reranker.model.parameters(), lr=args.rerank_lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), max(steps, 1))
    target_zero = None
    for epoch in range(1, args.rerank_epochs + 1):
        reranker.model.train()
        order = rng.permutation(len(gold))
        total = 0.0
        for step, start in enumerate(range(0, len(order), args.rerank_batch), 1):
            rows = order[start:start + args.rerank_batch]
            items = np.stack([np.r_[gold[r], rng.choice(negatives[r], size=group - 1,
                                                         replace=len(negatives[r]) < group - 1)]
                              for r in rows])
            logits = reranker.logits([queries[r] for r in rows for _ in range(group)],
                                     [products[i] for i in items.ravel()]).reshape(len(rows), group)
            target_zero = torch.as_tensor(np.zeros(len(rows), dtype=np.int64), device=reranker.device)
            loss = F.cross_entropy(logits, target_zero)  # gold is always column 0
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reranker.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += float(loss.detach())
            if step % 200 == 0 or start + len(rows) == len(order):
                log(f"Reranker epoch {epoch}, {start + len(rows)}/{len(order)}, loss={total / step:.4f}")
        on_epoch_end(epoch)
    del optimizer


# ----------------------------------------------------------------------------- outputs
def save_csv(path, rows, rankings, item_ids):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["query_id", *(f"item_id_{i}" for i in range(1, 11))])
        for row, ranking in zip(rows, rankings, strict=True):
            writer.writerow([row["query_id"], *(item_ids[i] for i in ranking)])
    temporary.replace(path)
    log(f"Saved {path}")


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


def method_predictions(pools, z, names, weights):
    valid = pools >= 0
    preds = {name: top_items(pools, np.where(valid, z[..., i].astype(np.float32), -np.inf))
             for i, name in enumerate(names) if name in CHANNELS}
    preds["rrf"] = top_items(pools, rrf_scores(pools, z, names, RRF_WEIGHTS))
    preds["fused"] = top_items(pools, weighted_scores(pools, z, names, weights))
    return preds


def diagnose(args, rows, review_texts, gold, pools, z, names, weights, category, catalog, lookup,
             fit_items):
    """Where does the gold product end up on holdout, and what do the misses look like?"""
    valid = pools >= 0
    scores = {"fused": weighted_scores(pools, z, names, weights),
              "rrf": rrf_scores(pools, z, names, RRF_WEIGHTS)}
    for i, name in enumerate(names):
        scores[name] = np.where(valid, z[..., i].astype(np.float32), -np.inf)
    ranks = {m: gold_ranks(pools, s, gold) for m, s in scores.items()}
    report = {"holdout_queries": len(rows), "methods": {m: rank_report(r) for m, r in ranks.items()}}

    fused_top = top_items(pools, scores["fused"], 10)
    miss = ranks["fused"] > 10
    known = {lookup[r["item_id"]]: r["category_path"] for r in rows}
    if category is not None:
        item_cat = [category.classes[c] for c in category.item_probs.argmax(axis=1)]
    def cat_of(i):
        return known.get(i) or (item_cat[i] if category is not None else None)
    same_cat = np.array([cat_of(t[0]) == r["category_path"] for t, r in zip(fused_top, rows)])
    top_level = np.array([str(cat_of(t[0])).split(" > ")[0] == r["category_path"].split(" > ")[0]
                          for t, r in zip(fused_top, rows)])
    length = np.array([sum(len(x) for x in g) for g in review_texts])
    quart = np.quantile(length, [0.25, 0.5, 0.75])
    groups = np.digitize(length, quart)
    report["misses"] = {
        "share_of_queries": float(miss.mean()),
        "top1_same_leaf_category": float(same_cat[miss].mean()),
        "top1_same_top_category": float(top_level[miss].mean()),
        "top1_is_fit_product": float(np.mean([t[0] in fit_items for t in fused_top[miss]])),
        "gold_in_top50_but_not_top10": float(np.mean((ranks["fused"] > 10) & (ranks["fused"] <= 50))),
    }
    report["hits"] = {"top1_same_leaf_category": float(same_cat[~miss].mean())}
    report["recall10_by_review_length_quartile"] = {
        f"Q{q + 1}": float(np.mean(ranks["fused"][groups == q] <= 10)) for q in range(4)}
    report["review_length_quartile_cutoffs_chars"] = [float(x) for x in quart]
    (args.output / "diagnostics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    def title(i):
        return (catalog[i].get("title") or "")[:150]
    lines, rng = [], np.random.default_rng(SEED)
    for label, mask in (("MISS (gold not in top-10)", miss), ("HIT", ~miss)):
        picks = rng.choice(np.where(mask)[0], size=min(15 if label.startswith("MISS") else 5, mask.sum()),
                           replace=False)
        for q in picks:
            r = rows[q]
            rank = ranks["fused"][q]
            lines.append(f"=== {label} | {r['query_id']} | gold rank {rank if np.isfinite(rank) else '>pool'}"
                         f" | {r['category_path']}")
            lines += [f"  review: {x[:200]}" for x in review_texts[q]]
            lines.append(f"  GOLD  : {title(gold[q])}")
            lines += [f"  TOP{k + 1}  : {title(i)}  [{cat_of(i)}]" for k, i in enumerate(fused_top[q][:3])]
            lines.append("")
    (args.output / "case_study.txt").write_text("\n".join(lines), encoding="utf-8")
    log("Diagnostics (holdout, fused): " + json.dumps(
        {k: round(v, 4) for k, v in report["methods"]["fused"].items() if k != "rank_histogram"}))
    log("Gold rank histogram (fused): " + json.dumps(
        {k: round(v, 4) for k, v in report["methods"]["fused"]["rank_histogram"].items()}))
    log("Misses: " + json.dumps({k: round(v, 4) for k, v in report["misses"].items()}))
    log("R@10 by review length quartile: " + json.dumps(
        {k: round(v, 4) for k, v in report["recall10_by_review_length_quartile"].items()}))
    log(f"Wrote {args.output / 'diagnostics.json'} and {args.output / 'case_study.txt'}")


# ----------------------------------------------------------------------------- main flow
def run(args):
    rng = np.random.default_rng(SEED)
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")
    args.output.mkdir(parents=True, exist_ok=True)
    for path in ("/", str(args.output.resolve())):
        total, _, free = shutil.disk_usage(path)
        log(f"Disk {path}: {free / 1e9:.1f} GB free of {total / 1e9:.1f} GB")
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
        required = {row["item_id"] for row in fit + tune + hold}
        catalog = [row for i, row in enumerate(catalog) if i < 128 or row["item_id"] in required]
        item_ids = [row["item_id"] for row in catalog]
        lookup = {item_id: i for i, item_id in enumerate(item_ids)}
    labelled = fit + tune + hold

    fields = [metadata(row) for row in catalog]
    item_texts = [" ".join(parts) for parts in fields]
    log("Building BM25 and character TF-IDF indices...")
    lexical = LexicalIndex(fields, args.bm25_k1, args.bm25_b)
    splits = [fit, tune, hold, test]
    review_groups = [[reviews(row) for row in rows] for rows in splits]
    texts = [[" ".join(group) for group in groups] for groups in review_groups]
    gold_fit, gold_tune, gold_hold, gold_all = [
        np.asarray([lookup[row["item_id"]] for row in rows], dtype=np.int64)
        for rows in (fit, tune, hold, labelled)
    ]
    names = [c for c in CHANNELS if c != "category" or args.category]

    category = None
    if args.category:
        log("Training category classifiers on the fit split...")
        category = CategoryModel().fit(texts[0], [r["category_path"] for r in fit], item_texts,
                                       {lookup[r["item_id"]]: r["category_path"] for r in fit})
        guess = category.query_probs(texts[1]).argmax(axis=1)
        truth = [category.classes.index(r["category_path"]) if r["category_path"] in category.classes
                 else -1 for r in tune]
        log(f"Category accuracy on tune: {np.mean(guess == np.asarray(truth)):.4f}")

    log(f"Loading {args.model}...")
    load_options = {"local_files_only": args.local_files_only, "trust_remote_code": False}
    cfg = preset(args.model)
    if cfg["revision"]:
        load_options["revision"] = cfg["revision"]
    tokenizer = AutoTokenizer.from_pretrained(args.model, **load_options)
    product_tokens = tokenize_products(tokenizer, fields, args.product_length, cfg["passage_prefix"])
    query_tokens = [tokenize_reviews(tokenizer, groups, args.query_length, cfg["query_prefix"])
                    for groups in review_groups]
    all_tokens = query_tokens[0] + query_tokens[1] + query_tokens[2]

    def pre_cache(label):  # pretrained embeddings: shareable between runs of the same base model
        if args.cache_dir is None or args.quick:
            return None
        suffix = "" if args.model == BASE_MODEL else "_" + slug(args.model)
        return args.cache_dir / f"pretrained_{label}{suffix}.pt"

    model = load_model(args.model, load_options, device, args)
    base_docs = encode(model, tokenizer, product_tokens, args, device, "pretrained catalog",
                       pre_cache("catalog"))
    base_q = [encode(model, tokenizer, tokens, args, device, f"pretrained {label}", pre_cache(label))
              for label, tokens in zip(("tune", "holdout", "test"), query_tokens[1:])]
    del model

    def channel_fn(split_texts, b_queries, t_queries, b_docs, t_docs, cat_model, neighbor=None):
        b_docs, t_docs = b_docs.to(device), t_docs.to(device)

        def scores(start, stop):
            block = split_texts[start:stop]
            out = {"bm25": lexical.word_scores(block), "character": lexical.char_scores(block),
                   "pretrained": dense_scores(b_queries[start:stop], b_docs, device),
                   "finetuned": dense_scores(t_queries[start:stop], t_docs, device)}
            if cat_model is not None:
                out["category"] = cat_model.scores(block)
            if neighbor is not None:
                out["neighbor"] = neighbor(t_queries[start:stop])
            return out
        return scores

    # ------------------------------------------------------------- phase 1: fit split
    val_source = args.init_model or args.model
    trains_val = not (args.predict_from or args.fixed_epochs) and args.epochs > 0
    log(f"Validation model: {val_source} ({'train ' + str(args.epochs) + ' epoch(s)' if trains_val else 'no training'})")
    model = load_model(val_source, load_options, device, args)
    checkpoint = args.output / "finetuned_model"
    best_epoch, epoch_scores = args.fixed_epochs, []
    if trains_val:
        negatives = build_negatives(lexical, texts[0], gold_fit, model, tokenizer, query_tokens[0],
                                    product_tokens, args, device, f"fit_{slug(val_source)}")
        state = {"best": -1.0}

        def evaluate(epoch):
            docs = encode(model, tokenizer, product_tokens, args, device, f"catalog epoch {epoch}")
            queries = encode(model, tokenizer, query_tokens[1], args, device, f"tune epoch {epoch}")
            score = dense_recall(queries, docs, gold_tune, device)
            epoch_scores.append({"epoch": epoch, "finetuned_tune_recall_at_10": score})
            log(f"Epoch {epoch} tune Recall@10 (finetuned): {score:.4f}")
            if score > state["best"]:
                state["best"], state["epoch"] = score, epoch
                model.save_pretrained(checkpoint, safe_serialization=True)
                tokenizer.save_pretrained(checkpoint)

        if args.init_model:  # epoch 0 = the starting model: round 2 must beat it to be kept
            evaluate(0)
        train_epochs(model, tokenizer, query_tokens[0], product_tokens, gold_fit, negatives,
                     args.epochs, args, device, rng, evaluate)
        best_epoch = state["epoch"]
        del model
        model = load_model(checkpoint, load_options, device, args)
    trained_val = trains_val or bool(args.init_model)
    val_docs = encode(model, tokenizer, product_tokens, args, device, "validation catalog")
    val_q = [encode(model, tokenizer, query_tokens[i], args, device, f"validation {label}")
             for i, label in ((1, "tune"), (2, "holdout"))]

    log("Scoring tune and holdout queries with every channel...")
    pools_tune, z_tune = build_pools(channel_fn(texts[1], base_q[0], val_q[0], base_docs, val_docs,
                                                category), len(tune), names, log=log)
    pools_hold, z_hold = build_pools(channel_fn(texts[2], base_q[1], val_q[1], base_docs, val_docs,
                                                category), len(hold), names, log=log)
    start_weights = {"bm25": 1.0, "character": 0.5, "pretrained": 0.5, "finetuned": 1.5, "category": 0.5}
    start_weights = {n: w for n, w in start_weights.items() if n in names}
    if trained_val:
        log("Tuning fusion weights on the tune split...")
        weights, _ = tune_weights(pools_tune, z_tune, names, gold_tune, start_weights, log=log)
    else:
        log("Validation model is untrained: keeping default fusion weights.")
        weights = start_weights
    tune_scores = {m: recall_at_10(p, gold_tune)
                   for m, p in method_predictions(pools_tune, z_tune, names, weights).items()}
    hold_scores = {m: recall_at_10(p, gold_hold)
                   for m, p in method_predictions(pools_hold, z_hold, names, weights).items()}
    selected = args.method if args.method != "auto" else max(tune_scores, key=tune_scores.get)
    log("Tune Recall@10:    " + json.dumps({k: round(v, 4) for k, v in tune_scores.items()}))
    log("Holdout Recall@10: " + json.dumps({k: round(v, 4) for k, v in hold_scores.items()}))
    log(f"Selected method: {selected}; fusion weights: {weights}; best epoch: {best_epoch}")

    reranker, rerank_info = None, {}
    if args.rerank:
        log(f"Preparing reranker {args.rerank_model}...")
        reranker = Reranker(args.rerank_model, device, args)
        rerank_queries = [budget_tokens(reranker.tokenizer, groups, args.rerank_query_length)
                          for groups in review_groups]
        rerank_products = reranker.products(fields, args.rerank_product_length)
        fit_q = encode(model, tokenizer, query_tokens[0], args, device, "validation fit queries")
        dense_negs = mine_model_negatives(fit_q, val_docs, gold_fit, device,
                                          args.rerank_skip, args.rerank_neg_depth)
        rerank_negs = [np.unique(np.r_[a, b]) for a, b in
                       zip(mine_negatives(lexical, texts[0], gold_fit), dense_negs)]
        del fit_q
        k = args.rerank_depth
        tune_items, tune_first = top_candidates(pools_tune, weighted_scores(pools_tune, z_tune, names, weights), k)
        hold_items, hold_first = top_candidates(pools_hold, weighted_scores(pools_hold, z_hold, names, weights), k)
        log(f"Gold within the top {k} fused candidates: tune {np.mean((tune_items == gold_tune[:, None]).any(1)):.4f}, "
            f"holdout {np.mean((hold_items == gold_hold[:, None]).any(1)):.4f}")
        state = {"best": tune_scores["fused"], "epoch": 0, "lambda": None, "by_epoch": []}

        def evaluate_reranker(epoch):
            ce = rerank_scores(reranker, rerank_queries[1], rerank_products, tune_items, label="tune")
            lam, score = tune_lambda(tune_items, ce, tune_first, gold_tune)
            only = recall_at_10(top_items(tune_items, combine_rerank(tune_items, ce, tune_first, 0.0)), gold_tune)
            state["by_epoch"].append({"epoch": epoch, "tune_recall_at_10": score, "lambda": lam,
                                      "reranker_only_tune_recall_at_10": only})
            log(f"Reranker epoch {epoch} tune Recall@10: {score:.4f} (lambda={lam}; reranker alone {only:.4f}; "
                f"fused {tune_scores['fused']:.4f})")
            if score > state["best"] + 1e-9:
                state.update(best=score, epoch=epoch, **{"lambda": lam})
                reranker.save(args.output / "reranker")

        log(f"Training the reranker on {len(fit)} fit queries ({args.rerank_group} products per query)...")
        train_reranker(reranker, rerank_queries[0], rerank_products, gold_fit, rerank_negs, args, rng,
                       evaluate_reranker)
        rerank_info = {"epoch": state["epoch"], "lambda": state["lambda"], "by_epoch": state["by_epoch"],
                       "depth": k}
        if state["epoch"] > 0:
            del reranker
            reranker = Reranker(args.output / "reranker", device, args)
            ce = rerank_scores(reranker, rerank_queries[2], rerank_products, hold_items, label="holdout")
            tune_scores["rerank"] = state["best"]
            hold_scores["rerank"] = recall_at_10(
                top_items(hold_items, combine_rerank(hold_items, ce, hold_first, state["lambda"])), gold_hold)
            if args.method == "auto":
                selected = max(tune_scores, key=tune_scores.get)
            log(f"Reranker: tune {tune_scores['rerank']:.4f}, holdout {hold_scores['rerank']:.4f} "
                f"(fused: tune {tune_scores['fused']:.4f}, holdout {hold_scores['fused']:.4f}); selected={selected}")
        else:
            log("Reranker never beat the fused ranking on tune: not used.")
            del reranker
            reranker = None

    if args.diagnose:
        diagnose(args, hold, review_groups[2], gold_hold, pools_hold, z_hold, names, weights,
                 category, catalog, lookup, {lookup[r["item_id"]] for r in fit})
    del pools_tune, z_tune, pools_hold, z_hold, val_docs, val_q

    metrics = {
        "model": args.model, "init_model": str(args.init_model), "init_full_model": str(args.init_full_model),
        "negatives": args.negatives, "hard_negatives": args.hard_negatives, "epochs": args.epochs,
        "learning_rate": args.learning_rate, "train_batch": args.train_batch,
        "bm25_k1": args.bm25_k1, "bm25_b": args.bm25_b, "category": args.category,
        "best_epoch": best_epoch, "epoch_scores": epoch_scores, "selected_method": selected,
        "fusion_weights": weights, "tune_recall_at_10": tune_scores, "holdout_recall_at_10": hold_scores,
        "reranker": rerank_info,
        "fit_rows": len(fit), "tune_rows": len(tune), "holdout_rows": len(hold), "quick": args.quick,
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if args.validate_only:
        return

    # ------------------------------------------------------------- phase 2: all labelled data
    if args.predict_from:
        final_source = args.predict_from
        del model
        model = load_model(final_source, load_options, device, args)
    elif args.full_train and not args.quick and best_epoch == 0:
        # Round 2 never beat its starting model on tune: keep the starting models as they are.
        final_source = args.init_full_model or val_source
        log(f"Round 2 did not beat the starting model on tune: predicting with {final_source}.")
        del model
        model = load_model(final_source, load_options, device, args)
    elif args.full_train and not args.quick:
        init_full = args.init_full_model or args.model
        del model
        model = load_model(init_full, load_options, device, args)
        log(f"Refitting on all {len(labelled)} training queries for {best_epoch} epoch(s) "
            f"from {init_full}...")
        negatives = build_negatives(lexical, texts[0] + texts[1] + texts[2], gold_all, model,
                                    tokenizer, all_tokens, product_tokens, args, device,
                                    f"all_{slug(init_full)}")
        full_dir = args.output / "full_model"

        def save_full(epoch):
            model.save_pretrained(full_dir, safe_serialization=True)
            tokenizer.save_pretrained(full_dir)

        train_epochs(model, tokenizer, all_tokens, product_tokens, gold_all, negatives,
                     best_epoch, args, device, rng, save_full)
        final_source = full_dir
    else:
        final_source = checkpoint if trains_val else val_source
    final_tag = slug(final_source)
    final_cache = args.output / "cache"

    if args.category:
        log("Training category classifiers on all labelled queries...")
        category = CategoryModel().fit(texts[0] + texts[1] + texts[2],
                                       [r["category_path"] for r in labelled], item_texts,
                                       {lookup[r["item_id"]]: r["category_path"] for r in labelled})
    final_docs = encode(model, tokenizer, product_tokens, args, device, "final catalog",
                        final_cache / f"{final_tag}_catalog.pt")
    test_q = encode(model, tokenizer, query_tokens[3], args, device, "final test",
                    final_cache / f"{final_tag}_test.pt")
    train_q = encode(model, tokenizer, all_tokens, args, device, "final train queries",
                     final_cache / f"{final_tag}_train.pt").to(device)
    train_items = gold_all
    n_products = len(item_ids)

    @torch.inference_mode()
    def neighbor(queries):
        """Similarity to the training review group of each training product (others: NaN)."""
        sims = (queries.to(device) @ train_q.T).float().cpu().numpy()
        out = np.full((len(sims), n_products), np.nan, dtype=np.float32)
        out[:, train_items] = sims
        return out

    names_test = names + ["neighbor"]
    log("Scoring test queries...")
    pools, z = build_pools(channel_fn(texts[3], base_q[2], test_q, base_docs, final_docs, category,
                                      neighbor),
                           len(test), names_test, checkpoint=args.output / f"pools_test_{final_tag}",
                           log=log)
    preds = method_predictions(pools, z, names_test, weights)
    if reranker is not None:
        items, first = top_candidates(pools, weighted_scores(pools, z, names_test, weights), args.rerank_depth)
        ce = rerank_scores(reranker, rerank_queries[3], rerank_products, items, label="test")
        preds["rerank"] = top_items(items, combine_rerank(items, ce, first, rerank_info["lambda"]))
    for name, rankings in preds.items():
        filename = (f"SMOKE_{name}.csv" if args.quick else
                    f"{args.student_id}_final.csv" if name == selected else f"ablation_{name}.csv")
        save_csv(args.output / filename, test, rankings, item_ids)

    # Kaggle-only variants (cannot be validated locally: tune/holdout gold are never train products)
    if not args.quick:
        base = (weighted_scores(pools, z, names_test, weights) if selected != "rrf"
                else rrf_scores(pools, z, names_test, RRF_WEIGHTS))
        variants = {"variant_dualsoftmax": dual_softmax(pools, base, n_products)}
        for w in args.neighbor_weights:
            with_neighbor = weighted_scores(pools, z, names_test, dict(weights, neighbor=w))
            variants[f"variant_neighbor_w{w:g}"] = with_neighbor
            share = np.isin(top_items(pools, with_neighbor)[:, 0], train_items).mean()
            log(f"Neighbor weight {w:g}: {share:.1%} of top-1 picks are training products")
        variants[f"variant_neighbor_w{args.neighbor_weights[0]:g}_dualsoftmax"] = dual_softmax(
            pools, weighted_scores(pools, z, names_test, dict(weights, neighbor=args.neighbor_weights[0])),
            n_products)
        share = np.isin(top_items(pools, base)[:, 0], train_items).mean()
        log(f"Main method: {share:.1%} of top-1 picks are training products")
        for name, scores in variants.items():
            save_csv(args.output / f"{name}.csv", test, top_items(pools, scores), item_ids)
    metrics.update({"final_model": str(final_source), "neighbor_weights": args.neighbor_weights})
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log("Done.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs_v2"))
    parser.add_argument("--student-id")
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train-batch", type=int, default=64,
                        help="Queries per step. Larger = more in-batch negatives. Lower it on OOM.")
    parser.add_argument("--hard-negatives", type=int, default=2, help="Hard negatives per query.")
    parser.add_argument("--negatives", choices=("bm25", "model"), default="bm25",
                        help="model = add hard negatives mined by the starting encoder (round 2).")
    parser.add_argument("--mine-skip", type=int, default=2)
    parser.add_argument("--mine-depth", type=int, default=30)
    parser.add_argument("--init-model", type=Path, default=None,
                        help="Start the fit-split training from this model (e.g. outputs_e5/finetuned_model).")
    parser.add_argument("--init-full-model", type=Path, default=None,
                        help="Start the all-data training from this model (e.g. outputs_e5/full_model).")
    parser.add_argument("--grad-checkpointing", action="store_true", help="Less GPU memory, ~30%% slower.")
    parser.add_argument("--encode-batch", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--query-length", type=int, default=320)
    parser.add_argument("--product-length", type=int, default=192)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--bm25-k1", type=float, default=8.0)
    parser.add_argument("--bm25-b", type=float, default=1.0)
    parser.add_argument("--no-category", dest="category", action="store_false")
    parser.add_argument("--neighbor-weights", type=float, nargs="+", default=[0.3, 1.0],
                        help="Weights for the Kaggle-only train-review neighbour variants.")
    parser.add_argument("--method", choices=("auto",) + METHODS, default="auto",
                        help="Method written to <id>_final.csv (auto = best on the tune split).")
    parser.add_argument("--no-full-train", dest="full_train", action="store_false")
    parser.add_argument("--fixed-epochs", type=int, default=0,
                        help="Skip fit-split training; refit on all data for this many epochs.")
    parser.add_argument("--predict-from", type=Path, default=None,
                        help="Skip all training and predict with this saved model.")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="Share pretrained/mining embeddings between runs (e.g. outputs_e5/cache).")
    parser.add_argument("--quick", action="store_true", help="Small smoke test; never submit its CSVs.")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--rerank", action="store_true",
                        help="Train a cross-encoder and rerank the top fused candidates.")
    parser.add_argument("--rerank-model", default=RERANK_MODEL)
    parser.add_argument("--rerank-depth", type=int, default=50, help="Fused candidates reranked per query.")
    parser.add_argument("--rerank-epochs", type=int, default=2)
    parser.add_argument("--rerank-lr", type=float, default=3e-5)
    parser.add_argument("--rerank-batch", type=int, default=8, help="Queries per step.")
    parser.add_argument("--rerank-group", type=int, default=8, help="1 gold + (group-1) negatives per query.")
    parser.add_argument("--rerank-neg-depth", type=int, default=30)
    parser.add_argument("--rerank-skip", type=int, default=0)
    parser.add_argument("--rerank-query-length", type=int, default=256)
    parser.add_argument("--rerank-grad-checkpointing", action="store_true",
                        help="Less GPU memory for large rerankers, ~30%% slower.")
    parser.add_argument("--rerank-product-length", type=int, default=224)
    parser.add_argument("--diagnose", action="store_true",
                        help="Write holdout rank analysis (diagnostics.json, case_study.txt).")
    args = parser.parse_args()
    if not (args.student_id or args.quick or args.validate_only):
        parser.error("--student-id is required when generating a submission.")
    if min(args.train_batch, args.encode_batch, args.threads, args.hard_negatives) < 1 or args.epochs < 0:
        parser.error("Batch sizes, threads and hard negatives must be positive; epochs >= 0.")
    if not (32 <= args.query_length <= 512 and 16 <= args.product_length <= 512):
        parser.error("Use 32-512 review tokens and 16-512 product tokens.")
    if args.fixed_epochs and (not args.full_train or args.quick or args.validate_only):
        parser.error("--fixed-epochs needs the full-train refit.")
    if not 0 < args.learning_rate < 1:
        parser.error("--learning-rate must be between 0 and 1.")
    if args.rerank_query_length + args.rerank_product_length + 3 > 512:
        parser.error("Reranker input is limited to 512 tokens (query + product + 3).")
    if args.rerank_group < 2 or args.rerank_depth < 10:
        parser.error("--rerank-group must be >= 2 and --rerank-depth >= 10.")
    if args.mine_depth <= args.mine_skip:
        parser.error("--mine-depth must be larger than --mine-skip.")
    with threadpool_limits(limits=args.threads):
        run(args)


if __name__ == "__main__":
    main()
