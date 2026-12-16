"""Train a dense bi-encoder and retrieve ten products per review group.

v2: optional second training round with hard negatives mined by the trained model itself,
score-level fusion with weights tuned on the tune split, a category channel, and extra
Kaggle-only variants (train-review neighbours, dual-softmax assignment).
"""
import argparse
import csv
import hashlib
import inspect
import json
import time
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

from autoresearch import bench
from ranking import (META_COMPONENTS, STAT_NAMES, CategoryModel, EraModel, LexicalIndex, SeenMatch,
                     StageModel, TextMatcher, TextMatcher2, SeenReviewMatcher, ensemble_scores, review_subsets, append_channel, extra_candidates, second_pass_features, top_by_score, clean, top, zscore_rows, pool_values, query_context, union_candidates,
                     build_pools, combine_rerank, dual_softmax, evaluate_stage, postprocess, gold_ranks, hit_mask,
                     lookup_scores, metadata, mine_negatives, paired, parse_stage_variant,
                     rank_report, recall_at_10, review_stats, reviews, rrf_scores, stage_extra, stage_features,
                     stage_matrix, top_candidates, top_items, tune_lambda, tune_weights, weighted_scores)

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
    print(f"[{time.strftime('%m-%d %H:%M')}] {message}", flush=True)


# ----------------------------------------------------------------------------- cache keys
# Caches are keyed by a fingerprint of the source code and settings their contents depend on, so an
# experiment that changes tokenization, reranker inputs or channel computation never reuses stale
# scores. LEGACY holds the fingerprints of the v10 code: caches written by v6-v10 keep their names.
POOLS_VERSION = 1  # bump when a candidate channel is computed differently (channel_fn in run())
LEGACY = {"enc": "0f8f99e995", "ce": "eee843917f", "pools_test": "83cac46534"}


def fingerprint(*parts):
    h = hashlib.sha1()
    for part in parts:
        h.update((inspect.getsource(part) if inspect.isroutine(part) or inspect.isclass(part)
                  else repr(part)).encode())
    return h.hexdigest()[:10]


def cache_suffix(kind, fp):
    return "" if LEGACY.get(kind) == fp else "_" + fp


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
@torch.inference_mode()
def knn_years(docs, items, years, device, k=20, temperature=0.05, block=4096):
    """Second era estimate: softmax-weighted mean review year of the k labelled products most
    similar to each product in the bi-encoder's product space (a product never counts itself)."""
    lab = docs[items].to(device).float()
    yrs = torch.tensor(np.asarray(years, dtype=np.float32), device=device)
    pos = np.full(len(docs), -1)
    pos[items] = np.arange(len(items))
    out = np.empty(len(docs))
    for start in range(0, len(docs), block):
        stop = min(start + block, len(docs))
        sims = docs[start:stop].to(device).float() @ lab.T
        rows = np.nonzero(pos[start:stop] >= 0)[0]
        if len(rows):
            sims[torch.as_tensor(rows, device=device), torch.as_tensor(pos[start:stop][rows], device=device)] = -float("inf")
        top = sims.topk(min(k, lab.shape[0] - 1), dim=1)
        w = torch.softmax(top.values / temperature, dim=1)
        out[start:stop] = (w * yrs[top.indices]).sum(dim=1).cpu().numpy()
    return out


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


def load_tokenizer(source, **options):
    """AutoTokenizer, falling back to the slow (pure sentencepiece) tokenizer when building the fast one
    fails, e.g. DeBERTa-v3's slow->fast conversion with an incompatible protobuf (run 041)."""
    try:
        return AutoTokenizer.from_pretrained(source, **options)
    except Exception as error:  # noqa: BLE001 - any conversion failure: the slow tokenizer gives the same ids
        log(f"Fast tokenizer for {source} failed ({error.__class__.__name__}); using the slow tokenizer")
        return AutoTokenizer.from_pretrained(source, use_fast=False, **options)


def _load_bin_as_safetensors(source, options):
    """Last resort for a hub model with only pytorch_model.bin: read the state dict with
    torch.load(weights_only=True) (safe), save it as safetensors in a local folder and load that."""
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file
    folder = Path(snapshot_download(source, allow_patterns=["*.json", "*.model", "*.txt", "pytorch_model.bin"]))
    local = Path(os.environ.get("HF_HOME", Path.home() / ".cache")) / "converted" / slug(source)
    if not (local / "model.safetensors").exists():
        local.mkdir(parents=True, exist_ok=True)
        state = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
        save_file({k: v.contiguous() for k, v in state.items()}, str(local / "model.safetensors"))
        for f in folder.iterdir():
            if f.name != "pytorch_model.bin" and f.is_file():
                shutil.copy(f, local / f.name)
    log(f"Loaded {source} from its pytorch_model.bin (converted to {local})")
    return AutoModelForSequenceClassification.from_pretrained(local, num_labels=1, use_safetensors=True,
                                                              local_files_only=True)


def profile_reranker(r, queries, products, gold, negatives, group, batch, lr, steps, total_steps, rng,
                     ckpt_off_from=None):
    """The train_reranker step (listwise CE, gold in column 0) for `steps` steps with the schedule of a full
    run of `total_steps` steps: loss per 20-step window, training pairs/s and peak VRAM, then (optionally)
    the same without gradient checkpointing."""
    optimizer = torch.optim.AdamW(r.model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), max(total_steps, 1))
    cuda = r.device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    r.model.train()
    order = rng.permutation(len(gold))
    losses, times, out = [], [], {}
    phase_start = 0
    for step in range(steps):
        if ckpt_off_from is not None and step == ckpt_off_from:
            out["ckpt_on_pairs_s"] = round(batch * group * (len(times) - 5) / max(sum(times[5:]), 1e-9), 1)
            out["ckpt_on_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if cuda else 0.0
            r.model.gradient_checkpointing_disable()
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            phase_start = len(times)
        rows = order[(step * batch) % len(order):][:batch]
        items = np.stack([np.r_[gold[i], rng.choice(negatives[i], size=group - 1,
                                                     replace=len(negatives[i]) < group - 1)] for i in rows])
        if cuda:
            torch.cuda.synchronize()
        t0 = time.time()
        try:
            logits = r.logits([queries[i] for i in rows for _ in range(group)],
                              [products[i] for i in items.ravel()]).reshape(len(rows), group)
            loss = F.cross_entropy(logits, torch.zeros(len(rows), dtype=torch.long, device=r.device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(r.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        except torch.cuda.OutOfMemoryError:
            out["ckpt_off_oom"] = 1
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            break
        if cuda:
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        losses.append(float(loss.detach()))
    t = times[phase_start + 5:]
    key = "ckpt_off" if ckpt_off_from is not None and phase_start else "ckpt_on"
    if t:
        out[f"{key}_pairs_s"] = round(batch * group * len(t) / max(sum(t), 1e-9), 1)
        out[f"{key}_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if cuda else 0.0
    out["loss"] = {f"w{i // 20:02d}": round(float(np.mean(losses[i:i + 20])), 4) for i in range(0, len(losses), 20)}
    out["steps_done"] = len(losses)
    out["chance_loss"] = round(float(np.log(group)), 4)
    del optimizer
    return out


class Reranker:
    """Cross-encoder: reads [CLS] reviews [SEP] product [SEP] together and outputs one score."""

    def __init__(self, source, device, args):
        local = Path(str(source)).exists()
        options = {"local_files_only": True if local else args.local_files_only}
        self.tokenizer = load_tokenizer(source, **options)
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
                model = _load_bin_as_safetensors(source, options)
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

    def to_bf16(self):
        """Inference only: keep the weights in bfloat16 (faster than autocasting fp32 weights)."""
        if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
            self.model.to(torch.bfloat16)
        return self


@torch.inference_mode()
def rerank_scores(reranker, queries, products, items, batch=256, label="", cache=None, chunk=2000):
    """Cross-encoder scores for every candidate (n, k). Pairs are batched by length to cut padding.
    With `cache` (a folder) every `chunk` queries is saved with its candidates; a later call reuses
    every (query, product) pair scored before, so an interrupted run resumes and later runs only score
    new pairs. The cache keeps the union of all pairs ever scored, so runs at a different depth or
    with different extra candidates do not discard each other's scores."""
    reranker.model.eval()
    out = np.full(items.shape, -np.inf, dtype=np.float32)
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    total, done, began = int((items >= 0).sum()), 0, time.time()
    scored, scoring_time = 0, 0.0
    for c_start in range(0, len(items), chunk):
        c_stop = min(c_start + chunk, len(items))
        saved = cache / f"{c_start:06d}_{c_stop:06d}.npz" if cache is not None else None
        need = items[c_start:c_stop] >= 0
        old_items = old_scores = None
        if saved is not None and saved.exists():
            part = np.load(saved)
            if part["items"].shape[0] == need.shape[0]:  # reuse every (query, product) pair scored before
                old_items, old_scores = part["items"], part["scores"]
                for r in range(len(need)):
                    hit = np.isin(items[c_start + r], old_items[r]) & need[r]
                    if hit.any():
                        lookup_row = dict(zip(old_items[r].tolist(), old_scores[r].tolist()))
                        cols_hit = np.nonzero(hit)[0]
                        out[c_start + r, cols_hit] = [lookup_row[x] for x in items[c_start + r, cols_hit]]
                        need[r, cols_hit] = False
            if not need.any():
                done += int((items[c_start:c_stop] >= 0).sum())
                continue
        rows, cols = np.nonzero(need)
        rows = rows + c_start
        lengths = np.array([len(queries[r]) + len(products[items[r, c]]) for r, c in zip(rows, cols)])
        order = np.argsort(lengths, kind="stable")
        rows, cols = rows[order], cols[order]
        t0 = time.time()
        for start in range(0, len(rows), batch):
            r, c = rows[start:start + batch], cols[start:start + batch]
            out[r, c] = reranker.logits([queries[i] for i in r], [products[i] for i in items[r, c]]).cpu().numpy()
        scored, scoring_time = scored + len(rows), scoring_time + time.time() - t0
        done += int((items[c_start:c_stop] >= 0).sum())
        if saved is not None:
            cur_items, cur_scores = items[c_start:c_stop], out[c_start:c_stop]
            if old_items is not None:  # keep the pairs scored before that are not candidates now
                rows_i, rows_s = [], []
                for r in range(len(cur_items)):
                    keep = cur_items[r] >= 0
                    extra_old = (old_items[r] >= 0) & ~np.isin(old_items[r], cur_items[r][keep])
                    rows_i.append(np.r_[cur_items[r][keep], old_items[r][extra_old]])
                    rows_s.append(np.r_[cur_scores[r][keep], old_scores[r][extra_old]])
                width = max(len(x) for x in rows_i)
                cur_items = np.full((len(rows_i), width), -1, dtype=np.int64)
                cur_scores = np.full((len(rows_i), width), -np.inf, dtype=np.float32)
                for r, (a, b) in enumerate(zip(rows_i, rows_s)):
                    cur_items[r, :len(a)], cur_scores[r, :len(b)] = a, b
            tmp = saved.with_name(saved.stem + ".tmp.npz")
            np.savez(tmp, items=cur_items, scores=cur_scores)
            tmp.replace(saved)
        rate = scored / max(scoring_time, 1e-9)
        log(f"Reranking {label}: {done}/{total} pairs ({time.time() - began:.0f}s; {scored} newly scored, "
            f"{rate:.0f} pairs/s, at most {(total - done) / max(rate, 1e-9) / 60:.0f} min left)")
    return out


def train_reranker(reranker, queries, products, gold, negatives, args, rng, on_epoch_end,
                   epochs=None, lr=None):
    group = args.rerank_group
    epochs = args.rerank_epochs if epochs is None else epochs
    steps = epochs * ((len(gold) + args.rerank_batch - 1) // args.rerank_batch)
    optimizer = torch.optim.AdamW(reranker.model.parameters(), lr=lr or args.rerank_lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), max(steps, 1))
    target_zero = None
    for epoch in range(1, epochs + 1):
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
def ar_dump_preds(out_dir, hold_rows, top_by_part, item_ids, aux):
    """Predictions for the locked autoresearch scorer: <out>/preds/{real,seen,unseen}.npz + manifest.json.
    Only product IDs of the top 10 per holdout query are written; the scorer reads gold labels itself."""
    preds = Path(out_dir) / "preds"
    preds.mkdir(parents=True, exist_ok=True)
    qids = np.array([r["query_id"] for r in hold_rows], dtype=str)
    ids = np.array(item_ids, dtype=str)
    for part in bench.PARTS:
        top10 = np.asarray(top_by_part[part])[:, :10]
        if (top10 < 0).any():
            raise ValueError(f"fewer than 10 candidates in part {part}")
        np.savez(preds / f"{part}.npz", query_ids=qids, top10=ids[top10])
    (preds / "manifest.json").write_text(json.dumps(bench.manifest(hold_rows)))
    (Path(out_dir) / "aux.json").write_text(json.dumps(aux, allow_nan=False))
    log(f"Wrote autoresearch predictions to {preds}")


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
    run_began = time.time()
    rng = np.random.default_rng(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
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

    enc_fp = fingerprint(tokenize_reviews, tokenize_products, embed, args.query_length, args.product_length,
                         cfg["query_prefix"], cfg["passage_prefix"])
    enc_sfx = cache_suffix("enc", enc_fp)
    split_fp = hashlib.sha1("|".join(r["query_id"] for r in tune + hold).encode()).hexdigest()[:8]

    def pre_cache(label):  # pretrained embeddings: shareable between runs of the same base model
        if args.cache_dir is None or args.quick:
            return None
        suffix = "" if args.model == BASE_MODEL else "_" + slug(args.model)
        return args.cache_dir / f"pretrained_{label}{suffix}{enc_sfx}.pt"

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
    shared = args.pool_cache is not None and not trains_val and not args.quick

    def enc_cache(name, source):
        return (args.pool_cache / "enc" / f"{name}_{slug(source)}{enc_sfx}_{split_fp}.pt") if shared else None

    pool_fp = fingerprint(build_pools, zscore_rows, top, LexicalIndex, CategoryModel, dense_scores, clean,
                          POOLS_VERSION, args.bm25_k1, args.bm25_b, args.category, enc_fp, args.model, str(val_source))

    def pool_ckpt(name):
        return (args.pool_cache / "pools" / f"{name}_{pool_fp}_{split_fp}") if shared else None

    val_docs = encode(model, tokenizer, product_tokens, args, device, "validation catalog",
                      enc_cache("val_catalog", val_source))
    val_q = [encode(model, tokenizer, query_tokens[i], args, device, f"validation {label}",
                    enc_cache(f"val_{label}", val_source))
             for i, label in ((1, "tune"), (2, "holdout"))]

    log("Scoring tune and holdout queries with every channel...")
    pools_tune, z_tune = build_pools(channel_fn(texts[1], base_q[0], val_q[0], base_docs, val_docs,
                                                category), len(tune), names, log=log,
                                     checkpoint=pool_ckpt(f"tune_{'_'.join(names)}"))
    pools_hold, z_hold = build_pools(channel_fn(texts[2], base_q[1], val_q[1], base_docs, val_docs,
                                                category), len(hold), names, log=log,
                                     checkpoint=pool_ckpt(f"holdout_{'_'.join(names)}"))
    names_v = list(names)  # tune/holdout channels (+ era)
    stats = era = seen_model = None
    if args.meta:
        # Review metadata. Seasons barely tell products apart, but *when a product was on sale*
        # does: its reviews cluster in its sales years (median 168 days apart for one product vs
        # 892 days for another product of the same category).
        stats = [review_stats([row["reviews"] for row in rows]) for rows in splits]
        log("Fitting the era model (product text -> mean review year) on fit products...")
        era = EraModel().fit(item_texts, gold_fit, stats[0][:, 0])
        log(f"Era model: mean absolute error on tune gold products "
            f"{np.mean(np.abs(era.pred[gold_tune] - stats[1][:, 0])):.2f} years "
            f"(always guessing the mean year: {np.mean(np.abs(stats[0][:, 0].mean() - stats[1][:, 0])):.2f})")
        z_tune = append_channel(pools_tune, z_tune, lambda s, e: era.scores(stats[1][s:e, 0]))
        z_hold = append_channel(pools_hold, z_hold, lambda s, e: era.scores(stats[2][s:e, 0]))
        names_v.append("era")
        era_knn = None
        if args.era_knn:
            era_knn = EraModel()
            era_knn.pred = knn_years(val_docs, gold_fit, stats[0][:, 0], device)
            log(f"Era from similar products: mean absolute error on tune gold products "
                f"{np.mean(np.abs(era_knn.pred[gold_tune] - stats[1][:, 0])):.2f} years (final stage only)")
        seen_model = SeenMatch().fit([row["reviews"] for row in fit], [row["category_path"] for row in fit])
        log(f"Seen-product match: pair accuracy {seen_model.pair_accuracy:.3f}, coefficients "
            + json.dumps(dict(zip(STAT_NAMES, np.round(seen_model.coef, 3).tolist()))))
    start_weights = {"bm25": 1.0, "character": 0.5, "pretrained": 0.5, "finetuned": 1.5, "category": 0.5}
    start_weights = {n: w for n, w in start_weights.items() if n in names}
    if trained_val:
        log("Tuning fusion weights on the tune split...")
        weights, _ = tune_weights(pools_tune, z_tune, names_v, gold_tune, start_weights, log=log)
    else:
        log("Validation model is untrained: keeping default fusion weights.")
        weights = start_weights
    tune_scores = {m: recall_at_10(p, gold_tune)
                   for m, p in method_predictions(pools_tune, z_tune, names_v, weights).items()}
    hold_scores = {m: recall_at_10(p, gold_hold)
                   for m, p in method_predictions(pools_hold, z_hold, names_v, weights).items()}
    if args.meta:
        no_era = {n: w for n, w in weights.items() if n != "era"}
        for label, pools_s, z_s, gold_s in (("tune", pools_tune, z_tune, gold_tune), ("holdout", pools_hold, z_hold, gold_hold)):
            off = recall_at_10(top_items(pools_s, weighted_scores(pools_s, z_s, names_v, no_era)), gold_s)
            log(f"Era channel (weight {weights.get('era', 0.0)}): fused {label} {off:.4f} without it")
    selected = args.method if args.method != "auto" else max(tune_scores, key=tune_scores.get)
    log("Tune Recall@10:    " + json.dumps({k: round(v, 4) for k, v in tune_scores.items()}))
    log("Holdout Recall@10: " + json.dumps({k: round(v, 4) for k, v in hold_scores.items()}))
    log(f"Selected method: {selected}; fusion weights: {weights}; best epoch: {best_epoch}")

    fit_q = None
    if args.neighbor or (args.rerank and args.rerank_epochs > 0):
        fit_q = encode(model, tokenizer, query_tokens[0], args, device, "validation fit queries",
                       enc_cache("val_fit", val_source))

    # ---- channels that only exist for training products, validated on a proxy split
    seen_names = (["neighbor"] if args.neighbor else []) + (["meta_seen"] if args.meta else [])
    seen_weights, seen_info, proxy = {n: 0.0 for n in seen_names}, {}, None
    if seen_names:
        # Test queries often describe products that also appear in train_gold, so the training
        # reviews of a candidate are evidence. tune/holdout gold products never appear in fit, so a
        # proxy is built: each query keeps 3 of its reviews; for a random `seen_fraction` of queries
        # the other 2 become "known training reviews" of the gold product. Fit products keep their
        # full training reviews (embedded by the fit-trained model, as at test time).
        log(f"Proxy validation for the training-product channels {seen_names} "
            f"(seen fraction {args.seen_fraction})...")
        base_model = load_model(args.model, load_options, device, args)
        proxy = {}
        for split_idx, label, gold_split in ((1, "tune", gold_tune), (2, "holdout", gold_hold)):
            rows = splits[split_idx]
            seen = np.random.default_rng(SEED + split_idx).random(len(rows)) < args.seen_fraction
            seen_rows = np.where(seen)[0]
            q_raw = [row["reviews"][:3] for row in rows]
            k_raw = [rows[r]["reviews"][3:] for r in seen_rows]
            q_groups = [reviews({"reviews": raw}) for raw in q_raw]
            q_tok = tokenize_reviews(tokenizer, q_groups, args.query_length, cfg["query_prefix"])
            px = {"groups": q_groups, "texts": [" ".join(g) for g in q_groups], "gold": gold_split,
                  "seen": seen, "known_items": gold_split[seen_rows],
                  "base_q": encode(base_model, tokenizer, q_tok, args, device, f"proxy {label} (pretrained)",
                                   enc_cache(f"proxy_{label}_pre", args.model)),
                  "val_q": encode(model, tokenizer, q_tok, args, device, f"proxy {label}",
                                  enc_cache(f"proxy_{label}", val_source))}
            if args.neighbor:
                k_tok = tokenize_reviews(tokenizer, [reviews({"reviews": raw}) for raw in k_raw],
                                         args.query_length, cfg["query_prefix"])
                px["known_q"] = (encode(model, tokenizer, k_tok, args, device, f"proxy {label} known reviews",
                                        enc_cache(f"proxy_{label}_known_sf{args.seen_fraction:g}", val_source))
                                 if k_tok else fit_q[:0])
            if args.meta:
                px["stats"], px["known_stats"] = review_stats(q_raw), review_stats(k_raw)
            proxy[label] = px
        del base_model
        names_px = names + (["neighbor"] if args.neighbor else [])
        names_px_all = names_px + (["era", "meta_seen"] if args.meta else []) + (["era_knn"] if args.era_knn else [])
        for label, px in proxy.items():
            neighbor_fn = None
            if args.neighbor:
                k_emb = torch.cat([fit_q, px["known_q"]]).to(device)
                k_items = np.concatenate([gold_fit, px["known_items"]])

                @torch.inference_mode()
                def neighbor_fn(queries, k_emb=k_emb, k_items=k_items):
                    sims = (queries.to(device) @ k_emb.T).float().cpu().numpy()
                    out = np.full((len(sims), len(item_ids)), np.nan, dtype=np.float32)
                    out[:, k_items] = sims
                    return out

            px["pools"], px["z"] = build_pools(channel_fn(px["texts"], px["base_q"], px["val_q"], base_docs,
                                                          val_docs, category, neighbor_fn),
                                               len(px["gold"]), names_px, log=log,
                                               checkpoint=pool_ckpt(f"proxy_{label}_sf{args.seen_fraction:g}_{'_'.join(names_px)}"))
            if args.meta:
                st = px["stats"]
                ki = np.concatenate([gold_fit, px["known_items"]])
                ks = np.concatenate([stats[0], px["known_stats"]])
                px["z"] = append_channel(px["pools"], px["z"], lambda s, e: era.scores(st[s:e, 0]))
                px["z"] = append_channel(px["pools"], px["z"],
                                         lambda s, e: seen_model.scores(st[s:e], ki, ks, len(item_ids)))
                if args.era_knn:
                    px["z"] = append_channel(px["pools"], px["z"], lambda s, e: era_knn.scores(st[s:e, 0]))
            for key in ("base_q", "val_q", "known_q"):
                px.pop(key, None)
            if args.neighbor:
                del k_emb

        def proxy_hits(label, w, feats=False):
            px = proxy[label]
            if feats:
                ranked = top_items(px["items"], weighted_scores(px["items"], px["F"], px["feat_names"], w))
            else:
                ranked = top_items(px["pools"], weighted_scores(px["pools"], px["z"], names_px_all, w))
            return (ranked == px["gold"][:, None]).any(axis=1)

        def proxy_report(w_off, w_on, feats=False):
            on, off = proxy_hits("holdout", w_on, feats), proxy_hits("holdout", w_off, feats)
            s = proxy["holdout"]["seen"]
            return {"off": float(off.mean()), "on": float(on.mean()),
                    "seen_off": float(off[s].mean()), "seen_on": float(on[s].mean()),
                    "unseen_off": float(off[~s].mean()), "unseen_on": float(on[~s].mean())}

        grid = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
        off_w = dict(weights, **{n: 0.0 for n in seen_names})
        tuned, _ = tune_weights(proxy["tune"]["pools"], proxy["tune"]["z"], names_px_all, proxy["tune"]["gold"],
                                off_w, grid=grid, log=log, tunable=seen_names)
        off_t, on_t = proxy_hits("tune", off_w).mean(), proxy_hits("tune", tuned).mean()
        if on_t < off_t + args.neighbor_min_gain:
            tuned = off_w
        if args.neighbor_weight is not None and args.neighbor:
            tuned["neighbor"] = args.neighbor_weight
        seen_weights = {n: float(tuned.get(n, 0.0)) for n in seen_names}
        seen_info = {"fused_weights": seen_weights, "seen_fraction": args.seen_fraction,
                     "fused_tune_proxy": {"off": float(off_t), "on": float(proxy_hits("tune", tuned).mean())},
                     "fused_holdout_proxy": proxy_report(off_w, tuned)}
        hp = seen_info["fused_holdout_proxy"]
        log(f"Training-product channels {seen_weights} (fused, no reranker): proxy tune {off_t:.4f} -> "
            f"{seen_info['fused_tune_proxy']['on']:.4f}; proxy holdout {hp['off']:.4f} -> {hp['on']:.4f} "
            f"(seen gold {hp['seen_off']:.4f} -> {hp['seen_on']:.4f}, unseen gold {hp['unseen_off']:.4f} -> {hp['unseen_on']:.4f})")

    reranker, rerank_info, extra, stage_gbdt = None, {}, None, None
    pp_val = None  # --dump-final-scores: validation models and raw scores of the chosen final stage
    ar_aux = {"setup_s": round(time.time() - run_began, 1)}
    text_matcher = TextMatcher(fields) if args.stage_text else None
    text_matcher2 = TextMatcher2(fields) if args.stage_text2 else None
    if args.stage_seenrev_qens and args.stage_seenrev_qrev <= 0:
        raise SystemExit("--stage-seenrev-qens needs --stage-seenrev-qrev N (the subset size)")
    seen_rev = (SeenReviewMatcher([[clean(r["text"]) for r in row["reviews"]] for row in fit],
                                  query_reviews=args.stage_seenrev_qrev, drop_frac=args.stage_seenrev_nofrac)
                if args.stage_seenrev else None)
    seen_rev_refs = {}

    def seenrev_ref(known_items, known_rows):
        key = (len(known_rows), id(known_rows[-1]) if known_rows else 0)
        if key not in seen_rev_refs:
            seen_rev_refs[key] = seen_rev.references(known_items, [row["reviews"] for row in known_rows])
        return seen_rev_refs[key]
    stage_choice = stage_base = stage_base_choice = None
    stage_reranker2 = stage_r2_tag = None
    stage_reranker2b = stage_r2b_tag = None
    stage_reranker2c = stage_r2c_tag = stage_c_queries = stage_c_products = None
    stage_rev_scores = None
    stage_weights, stage_seen = None, {n: 0.0 for n in seen_names}
    if args.rerank:
        def make_reranker(source):
            r = Reranker(source, device, args)
            return r.to_bf16() if args.rerank_bf16 else r

        def train_reranker2(init, rq, q_dense, docs, gold, rows, cat, tag_parts, label, products=None, out_dir=None,
                            neg_source="dense", group=None, lr=None, profile=0):
            """Second-pass reranker: `init` continued on (rq, gold) with the bi-encoder's top candidates of the
            gold's predicted category as negatives. Cached by a fingerprint of the recipe and its inputs."""
            tag = fingerprint(train_reranker, Reranker.logits, Reranker.products, budget_tokens, str(init),
                              args.rerank2_group, args.rerank2_batch, args.rerank2_epochs, args.rerank2_lr,
                              args.rerank2_neg_depth, args.rerank_query_length, args.rerank_product_length,
                              *tag_parts,
                              *(() if neg_source == "dense" else
                                ("negsrc", neg_source, args.rerank2_neg_pool, args.rerank2_neg_rerank)))
            cached = (args.pool_cache / "reranker2" / tag) if args.pool_cache else args.output / f"reranker2_{tag}"
            out = Path(out_dir) if out_dir else cached
            if out_dir and not (out / "model.safetensors").exists() and (cached / "model.safetensors").exists():
                shutil.copytree(cached, out, dirs_exist_ok=True)  # the same recipe was trained before: reuse it
            if profile or not (out / "model.safetensors").exists():
                began_r2 = time.time()
                dense = mine_model_negatives(q_dense, docs, gold, device, 0, args.rerank2_neg_depth)
                pred = cat.item_probs.argmax(axis=1) if cat is not None else None
                c2i = {c: i for i, c in enumerate(cat.classes)} if cat is not None else {}
                negs = []
                for row_i, cand in enumerate(dense):
                    if pred is not None:
                        g = c2i.get(rows[row_i]["category_path"], -1)
                        cand = np.r_[cand[pred[cand] == g], cand[pred[cand] != g]]
                    negs.append(np.asarray(cand[:max(2 * (group or args.rerank2_group), 16)]))
                if neg_source != "dense":
                    # Negatives the first reranker itself ranks highest: score the bi-encoder's top
                    # `neg_pool` non-gold products of every fit query with the first reranker and put
                    # its top `neg_rerank` first ("mix": then the same-category dense ones; "rerank": the
                    # rest of the pool in reranker order).
                    pool = np.asarray(mine_model_negatives(q_dense, docs, gold, device, 0, args.rerank2_neg_pool))
                    sc = rerank_scores(reranker, rq, rerank_products if products is None else products, pool,
                                       label=" (2nd-pass negatives)",
                                       cache=ce_cache("r2neg", f"{init}_{args.rerank2_neg_pool}_{tag_parts[-1]}"))
                    ranked = np.take_along_axis(pool, np.argsort(-sc, axis=1, kind="stable"), axis=1)
                    keep = max(2 * args.rerank2_group, 16)
                    for row_i in range(len(negs)):
                        head = ranked[row_i] if neg_source == "rerank" else ranked[row_i, :args.rerank2_neg_rerank]
                        tail = negs[row_i][~np.isin(negs[row_i], head)]
                        negs[row_i] = np.r_[head, tail][:keep]
                a2 = argparse.Namespace(**vars(args))
                a2.rerank_group, a2.rerank_batch, a2.rerank_grad_checkpointing = (
                    group or args.rerank2_group, args.rerank2_batch, True)
                r2 = Reranker(init, device, a2)
                if profile:
                    profile_and_exit(r2, rq, products, gold, negs, a2, lr or args.rerank2_lr, profile)
                log(f"Training the second-pass reranker{label} from {init} on {len(rq)} queries "
                    f"({args.rerank2_epochs} epoch(s), group {args.rerank2_group}, same-category negatives first)...")
                train_reranker(r2, rq, rerank_products if products is None else products, gold, negs, a2,
                               np.random.default_rng(SEED + 7),
                               lambda epoch: None, epochs=args.rerank2_epochs, lr=lr or args.rerank2_lr)
                r2.save(out)
                del r2
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                ar_aux["rerank2" + label.strip().replace(" ", "_").replace("(", "").replace(")", "") + "_train_s"] = \
                    round(time.time() - began_r2, 1)
            return out, tag

        def profile_and_exit(r_new, rq_new, products_new, gold, negs, a2, lr_new, steps):
            """--rerank2c-profile: measure the new second-pass model (and the ELECTRA recipe for calibration)
            on the real data, estimate the full run, write the numbers to aux.json and stop."""
            total = args.rerank2_epochs * ((len(gold) + a2.rerank_batch - 1) // a2.rerank_batch)
            g = a2.rerank_group
            prof = {"group": g, "batch": a2.rerank_batch, "lr": lr_new, "full_steps": total,
                    "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)
                    if torch.cuda.is_available() else 0.0}
            prof["new"] = profile_reranker(r_new, rq_new, products_new, gold, negs, g, a2.rerank_batch, lr_new,
                                           steps, total, np.random.default_rng(SEED + 7),
                                           ckpt_off_from=int(steps * 0.75))
            n_inf = min(300, len(rq_new))
            items_inf = np.stack([np.r_[gold[i], negs[i][:15]] for i in range(n_inf)])
            r_new.model.gradient_checkpointing_disable()
            r_new.to_bf16()
            t0 = time.time()
            rerank_scores(r_new, rq_new, products_new, items_inf, label="profile (new model)")
            prof["new"]["infer_pairs_s"] = round(items_inf.size / max(time.time() - t0, 1e-9), 1)
            del r_new
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            r_old = Reranker(args.rerank2_init or args.rerank_model, device, a2)
            prof["electra"] = profile_reranker(r_old, rerank_queries[0], rerank_products, gold, negs, g,
                                               a2.rerank_batch, args.rerank2_lr, min(60, steps), total,
                                               np.random.default_rng(SEED + 7))
            r_old.model.gradient_checkpointing_disable()
            r_old.to_bf16()
            t0 = time.time()
            rerank_scores(r_old, rerank_queries[0], rerank_products, items_inf, label="profile (ELECTRA)")
            prof["electra"]["infer_pairs_s"] = round(items_inf.size / max(time.time() - t0, 1e-9), 1)
            # full-run estimates (minutes): training at the measured speed; second-pass scoring of the top 30 of
            # the validation parts (real + seen + unseen proxy for tune and holdout) and of the test queries
            n_val = 3 * (len(review_groups[1]) + len(review_groups[2]))
            pairs_inf = args.rerank2_topk * (n_val + len(review_groups[3]))
            for key in ("new", "electra"):
                for ck in ("ckpt_on", "ckpt_off"):
                    sp = prof[key].get(f"{ck}_pairs_s")
                    if sp:
                        prof[key][f"est_train_min_{ck}"] = round(total * a2.rerank_batch * g / sp / 60, 1)
                prof[key]["est_infer_min"] = round(pairs_inf / max(prof[key]["infer_pairs_s"], 1e-9) / 60, 1)
            prof["infer_pairs"] = pairs_inf
            ar_aux["profile"] = prof
            if args.ar_dump:
                Path(args.ar_dump).mkdir(parents=True, exist_ok=True)
                (Path(args.ar_dump) / "aux.json").write_text(json.dumps(ar_aux, allow_nan=False))
            log(f"Profile written ({json.dumps(prof)}); stopping as asked (--rerank2c-profile)")
            raise SystemExit(0)

        ce_sfx = cache_suffix("ce", fingerprint(budget_tokens, Reranker.products, Reranker.logits, clean, reviews,
                                                 metadata, args.rerank_query_length, args.rerank_product_length))

        def ce_cache(label, source):
            return args.output / "ce" / f"{label}_{slug(source)}{ce_sfx}"

        log(f"Preparing reranker {args.rerank_model}...")
        reranker = make_reranker(args.rerank_model)
        rerank_queries = [budget_tokens(reranker.tokenizer, groups, args.rerank_query_length)
                          for groups in review_groups]
        rerank_products = reranker.products(fields, args.rerank_product_length)
        rerank_negs = None
        if args.rerank_epochs > 0:
            dense_negs = mine_model_negatives(fit_q, val_docs, gold_fit, device,
                                              args.rerank_skip, args.rerank_neg_depth)
            rerank_negs = [np.unique(np.r_[a, b]) for a, b in
                           zip(mine_negatives(lexical, texts[0], gold_fit), dense_negs)]
        k = args.rerank_depth
        tune_items, tune_first = top_candidates(pools_tune, weighted_scores(pools_tune, z_tune, names_v, weights), k)
        hold_items, hold_first = top_candidates(pools_hold, weighted_scores(pools_hold, z_hold, names_v, weights), k)
        log(f"Gold within the top {k} fused candidates: tune {np.mean((tune_items == gold_tune[:, None]).any(1)):.4f}, "
            f"holdout {np.mean((hold_items == gold_hold[:, None]).any(1)):.4f}")
        state = {"best": tune_scores["fused"], "epoch": 0, "lambda": None, "by_epoch": []}

        def evaluate_reranker(epoch):
            cache = ce_cache("tune", args.rerank_model) if args.rerank_epochs == 0 else None
            ce = rerank_scores(reranker, rerank_queries[1], rerank_products, tune_items, label="tune", cache=cache)
            lam, score = tune_lambda(tune_items, ce, tune_first, gold_tune)
            only = recall_at_10(top_items(tune_items, combine_rerank(tune_items, ce, tune_first, 0.0)), gold_tune)
            state["by_epoch"].append({"epoch": epoch, "tune_recall_at_10": score, "lambda": lam,
                                      "reranker_only_tune_recall_at_10": only})
            log(f"Reranker epoch {epoch} tune Recall@10: {score:.4f} (lambda={lam}; reranker alone {only:.4f}; "
                f"fused {tune_scores['fused']:.4f})")
            if score > state["best"] + 1e-9:
                state.update(best=score, epoch=epoch, ce_tune=ce, **{"lambda": lam})
                if args.rerank_epochs > 0:
                    reranker.save(args.output / "reranker")

        if Path(str(args.rerank_model)).exists():  # already-trained reranker: epoch 0 = as it is
            evaluate_reranker(0)
        if args.rerank_epochs > 0:
            log(f"Training the reranker on {len(fit)} fit queries ({args.rerank_group} products per query)...")
            train_reranker(reranker, rerank_queries[0], rerank_products, gold_fit, rerank_negs, args, rng,
                           evaluate_reranker)
        rerank_info = {"epoch": state["epoch"], "lambda": state["lambda"], "by_epoch": state["by_epoch"],
                       "depth": k}
        if state["lambda"] is not None:  # beat fused on tune at some epoch (0 = starting reranker)
            if args.rerank_epochs > 0:
                del reranker
                reranker = make_reranker(args.output / "reranker")
                hold_cache = None
            else:
                hold_cache = ce_cache("holdout", args.rerank_model)
            ce_tune = state.pop("ce_tune")
            ce_hold = rerank_scores(reranker, rerank_queries[2], rerank_products, hold_items, label="holdout",
                                    cache=hold_cache)
            tune_scores["rerank"] = state["best"]
            hold_scores["rerank"] = recall_at_10(
                top_items(hold_items, combine_rerank(hold_items, ce_hold, hold_first, state["lambda"])), gold_hold)
            stage_weights = {"rerank": 1.0, "fused": state["lambda"]}
            rr_names, ces_tune, ces_hold = ["rerank"], [ce_tune], [ce_hold]
            if args.rerank_extra:
                log(f"Second reranker {args.rerank_extra}...")
                extra = make_reranker(args.rerank_extra)
                extra_queries = [budget_tokens(extra.tokenizer, groups, args.rerank_query_length)
                                 for groups in review_groups]
                extra_products = extra.products(fields, args.rerank_product_length)
                ces_tune.append(rerank_scores(extra, extra_queries[1], extra_products, tune_items, label="tune (2nd)",
                                              cache=ce_cache("tune", args.rerank_extra)))
                ces_hold.append(rerank_scores(extra, extra_queries[2], extra_products, hold_items,
                                              label="holdout (2nd)", cache=ce_cache("holdout", args.rerank_extra)))
                rr_names.append("rerank2")
            stage_names, z_tune_s, z_hold_s = list(names_v), z_tune, z_hold
            if args.era_knn:  # final stage only: the candidates stay those of the fused ranking
                z_tune_s = append_channel(pools_tune, z_tune_s, lambda s, e: era_knn.scores(stats[1][s:e, 0]))
                z_hold_s = append_channel(pools_hold, z_hold_s, lambda s, e: era_knn.scores(stats[2][s:e, 0]))
                stage_names.append("era_knn")
            if args.rerank_weights or extra is not None:
                # Final stage with every channel (and every reranker) weighted, tuned on tune. It
                # starts from the lambda combination, so it is kept only if it gains clearly on tune.
                feat_names = ["fused"] + stage_names + rr_names
                F_tune = stage_features(tune_items, tune_first, pools_tune, z_tune_s, ces_tune)
                F_hold = stage_features(hold_items, hold_first, pools_hold, z_hold_s, ces_hold)
                log("Tuning final-stage weights on the tune split...")
                w_stage, score = tune_weights(tune_items, F_tune, feat_names, gold_tune, stage_weights, log=log)
                tune_scores["rerank_w"] = score
                hold_scores["rerank_w"] = recall_at_10(
                    top_items(hold_items, weighted_scores(hold_items, F_hold, feat_names, w_stage)), gold_hold)
                use_w = score >= tune_scores["rerank"] + args.rerank_weights_min_gain
                log(f"Final-stage weights: tune {score:.4f}, holdout {hold_scores['rerank_w']:.4f} "
                    f"(lambda only: tune {tune_scores['rerank']:.4f}, holdout {hold_scores['rerank']:.4f}) -> "
                    f"{'kept' if use_w else 'not kept (tune gain below ' + str(args.rerank_weights_min_gain) + ')'}")
                rerank_info["stage_weights_tuned"] = w_stage
                rerank_info["stage_weights_kept"] = bool(use_w)
            if args.method == "auto":
                choice = {m: v for m, v in tune_scores.items()
                          if m != "rerank_w" or rerank_info.get("stage_weights_kept")}
                selected = max(choice, key=choice.get)
            if selected == "rerank_w":
                stage_weights = rerank_info["stage_weights_tuned"]
            rerank_info["stage_weights"] = stage_weights
            rerank_info["rerankers"] = rr_names
            log(f"Reranker: tune {tune_scores['rerank']:.4f}, holdout {hold_scores['rerank']:.4f} "
                f"(fused: tune {tune_scores['fused']:.4f}, holdout {hold_scores['fused']:.4f}); selected={selected}")

            if seen_names and selected.startswith("rerank"):
                # Training-product channels in the final stage, tuned on the proxy with the rerankers.
                # Candidates come from the fused ranking without them (as for tune and test).
                for label, px in proxy.items():
                    items_px, first_px = top_candidates(px["pools"], weighted_scores(
                        px["pools"], px["z"], names_px_all, dict(weights)), k)
                    rq = budget_tokens(reranker.tokenizer, px["groups"], args.rerank_query_length)
                    ces = [rerank_scores(reranker, rq, rerank_products, items_px, label=f"proxy {label}",
                                         cache=ce_cache(f"proxy_{label}", args.rerank_model)
                                         if args.rerank_epochs == 0 else None)]
                    if extra is not None:
                        rq2 = budget_tokens(extra.tokenizer, px["groups"], args.rerank_query_length)
                        ces.append(rerank_scores(extra, rq2, extra_products, items_px, label=f"proxy {label} (2nd)",
                                                 cache=ce_cache(f"proxy_{label}", args.rerank_extra)))
                    px["items"], px["first"], px["ces"] = items_px, first_px, ces
                    px["F"] = stage_features(items_px, first_px, px["pools"], px["z"], ces)
                    px["feat_names"] = ["fused"] + names_px_all + rr_names
                off_s = dict(stage_weights, **{n: 0.0 for n in seen_names})
                tuned_s, _ = tune_weights(proxy["tune"]["items"], proxy["tune"]["F"], proxy["tune"]["feat_names"],
                                          proxy["tune"]["gold"], off_s, grid=grid, log=log, tunable=seen_names)
                off_t, on_t = proxy_hits("tune", off_s, True).mean(), proxy_hits("tune", tuned_s, True).mean()
                if on_t < off_t + args.neighbor_min_gain:
                    tuned_s = off_s
                stage_seen = {n: float(tuned_s.get(n, 0.0)) for n in seen_names}
                seen_info.update(stage_weights=stage_seen,
                                 stage_tune_proxy={"off": float(off_t), "on": float(proxy_hits("tune", tuned_s, True).mean())},
                                 stage_holdout_proxy=proxy_report(off_s, tuned_s, True))
                hp = seen_info["stage_holdout_proxy"]
                log(f"Training-product channels {stage_seen} (final stage, with reranker): proxy tune {off_t:.4f} -> "
                    f"{seen_info['stage_tune_proxy']['on']:.4f}; proxy holdout {hp['off']:.4f} -> {hp['on']:.4f} "
                    f"(seen gold {hp['seen_off']:.4f} -> {hp['seen_on']:.4f}, unseen gold {hp['unseen_off']:.4f} -> {hp['unseen_on']:.4f})")

                if args.stage_model == "gbdt" and args.meta:
                    # Learned final stage. Test mixes two cases, so it is trained and judged on both:
                    # real tune/holdout queries (5 reviews, gold never a training product, review
                    # statistics matched against fit products) and proxy queries (3 reviews) whose gold
                    # has 2 known reviews -- every proxy query is used this way here, since candidates
                    # and reranker scores do not depend on which golds are "known".
                    # Objective J = (1 - seen_fraction) * R@10(real) + seen_fraction * R@10(proxy seen).
                    sf, M, T = args.seen_fraction, args.seen_candidates, args.seen_known_candidates
                    meta_names = ["meta_seen"] + list(META_COMPONENTS)
                    w_seen_fused = dict(weights, **seen_weights)
                    # Query context (spread of review years, ...) depends on how many reviews a query has.
                    # Real queries have 5 and proxy queries 3, so it would let the model tell the cases
                    # apart by length instead of by evidence (v8: validation +2%p, Kaggle -0.2%p).
                    use_ctx = args.stage_query_context
                    q_ctx = [query_context([row["reviews"] for row in rows]) if use_ctx else None for rows in splits]
                    u_share = args.proxy_unseen_share

                    def add_meta(pools_s, z_s, st_q, known_items, known_stats):
                        z_s = append_channel(pools_s, z_s, lambda s, e: seen_model.scores(
                            st_q[s:e], known_items, known_stats, len(item_ids)))
                        for j in META_COMPONENTS.values():
                            z_s = append_channel(pools_s, z_s, lambda s, e, j=j: SeenMatch.component_scores(
                                st_q[s:e], known_items, known_stats, len(item_ids), j))
                        return z_s

                    def seen_more(pools_s, z_s, names_s, base_items, known_items):
                        """Training-product candidates: the top M of the fused ranking with the training-
                        product channels, then T more training products not yet among the candidates."""
                        if (M > 0 or T > 0) and any(seen_weights.values()):
                            return extra_candidates(pools_s, weighted_scores(pools_s, z_s, names_s, w_seen_fused),
                                                    base_items, known_items, M, T)
                        return None

                    def candidates(base_items, more, d):
                        """Final-stage candidates at depth d: the top d of the fused ranking + `more`."""
                        it = base_items[:, :d]
                        return union_candidates(it, more) if more is not None else it

                    def score_all(q_main, q_extra, items_s, label):
                        ces = [rerank_scores(reranker, q_main, rerank_products, items_s, label=label,
                                             cache=ce_cache(label, args.rerank_model) if args.rerank_epochs == 0 else None)]
                        if extra is not None:
                            ces.append(rerank_scores(extra, q_extra, extra_products, items_s, label=label + " (2nd)",
                                                     cache=ce_cache(label, args.rerank_extra)))
                        return ces

                    # Second-pass reranker (--rerank2): the first reranker continued on fit queries whose
                    # negatives are the bi-encoder's top candidates of the gold's predicted category (the
                    # look-alikes most errors pick). It scores only the top-K of the first reranker.
                    reranker2, r2_tag = None, None
                    if args.rerank2:
                        q_fit2 = fit_q if fit_q is not None else encode(model, tokenizer, query_tokens[0], args, device,
                                                                        "validation fit queries")
                        r2_dir, r2_tag = train_reranker2(args.rerank2_init or args.rerank_model, rerank_queries[0],
                                                         q_fit2, val_docs, gold_fit, fit, category,
                                                         (str(val_source), split_fp), "",
                                                         out_dir=args.rerank2_dir,
                                                         neg_source=args.rerank2_neg_source)
                        log(f"Second-pass reranker: {r2_dir} ({r2_tag})")
                        for extra_round in range(args.rerank2_more):
                            # one more epoch of the same recipe, continued from the cached model (the
                            # epoch-1 model and its scores stay cached for the incumbent)
                            r2_dir, r2_tag = train_reranker2(r2_dir, rerank_queries[0], q_fit2, val_docs, gold_fit,
                                                             fit, category, (str(val_source), split_fp, "more", r2_tag),
                                                             f" (round {extra_round + 2})")
                        reranker2 = make_reranker(r2_dir)
                    # --rerank2b: the same recipe on the extra (MiniLM) reranker: a second, different model of
                    # the look-alike decision (017 showed the final stage needs new information, not finer
                    # slices of the same evidence).
                    reranker2b, r2b_tag = None, None
                    if args.rerank2b and extra is not None:
                        q_fit2 = fit_q if fit_q is not None else encode(model, tokenizer, query_tokens[0], args, device,
                                                                        "validation fit queries")
                        r2b_dir, r2b_tag = train_reranker2(args.rerank_extra, extra_queries[0], q_fit2, val_docs,
                                                           gold_fit, fit, category, (str(val_source), split_fp, "b"),
                                                           " (b)", products=extra_products)
                        reranker2b = make_reranker(r2b_dir)

                    # --rerank-rev: a per-review cross-encoder (late fusion, as in reviewed-item retrieval):
                    # the first reranker continued on (one review, product) pairs of fit queries with the same
                    # same-category negatives; each review is then scored on its own against the first
                    # reranker's top --rerank-rev-topk and the max / mean over reviews become features. The
                    # concatenated input gives each review ~50 tokens; here every review gets the full budget.
                    reranker_rev, rev_tag = None, None
                    if args.rerank_rev:
                        q_fit2 = fit_q if fit_q is not None else encode(model, tokenizer, query_tokens[0], args, device,
                                                                        "validation fit queries")
                        pick = np.random.default_rng(SEED + 11)
                        one = [[g[int(pick.integers(len(g)))]] if g else [""] for g in review_groups[0]]
                        rq_one = budget_tokens(reranker.tokenizer, one, args.rerank_rev_length)
                        rev_dir, rev_tag = train_reranker2(args.rerank_model, rq_one, q_fit2, val_docs, gold_fit, fit,
                                                           category, (str(val_source), split_fp, "rev",
                                                                      args.rerank_rev_length), " (per review)")
                        reranker_rev = make_reranker(rev_dir)

                    reranker2c, r2c_tag, c_products, c_queries, c_tok = None, None, None, None, None
                    if args.rerank2c:
                        c_tok = Reranker.__new__(Reranker)
                        c_tok.tokenizer = load_tokenizer(args.rerank2c, local_files_only=args.local_files_only)
                        c_products = Reranker.products(c_tok, fields, args.rerank_product_length)
                        c_queries = [budget_tokens(c_tok.tokenizer, g, args.rerank_query_length) for g in review_groups]
                        q_fit2 = fit_q if fit_q is not None else encode(model, tokenizer, query_tokens[0], args, device,
                                                                        "validation fit queries")
                        r2c_dir, r2c_tag = train_reranker2(
                            args.rerank2c, c_queries[0], q_fit2, val_docs, gold_fit, fit, category,
                            (str(val_source), split_fp, "c", args.rerank2c_group, args.rerank2c_lr), " (c)",
                            products=c_products, group=args.rerank2c_group, lr=args.rerank2c_lr,
                            profile=args.rerank2c_profile)
                        log(f"Second-pass reranker c: {r2c_dir} ({r2c_tag})")
                        reranker2c = make_reranker(r2c_dir)

                    def r2c_scores(groups, queries_tok, items_full, first_scores, label):
                        if reranker2c is None:
                            return None
                        qt = queries_tok if queries_tok is not None else budget_tokens(
                            c_tok.tokenizer, groups, args.rerank_query_length)
                        top = top_by_score(items_full, first_scores, args.rerank2_topk)
                        sc = rerank_scores(reranker2c, qt, c_products, top, label=f"{label} (2nd pass c)",
                                           cache=args.output / "ce" / f"{label}_r2c_{r2c_tag}")
                        return lookup_scores(top, sc, items_full, missing="-inf")

                    def rev_scores(groups, items_full, first_scores, label):
                        """(max, mean) over a query's reviews of the per-review scores of the top-K candidates
                        (-inf elsewhere), or None."""
                        if reranker_rev is None:
                            return None
                        top = top_by_score(items_full, first_scores, args.rerank_rev_topk)
                        n_rev = max(len(g) for g in groups)
                        per = np.full((len(groups), top.shape[1], n_rev), np.nan, dtype=np.float32)
                        for j in range(n_rev):
                            has = np.asarray([j < len(g) and bool(g[j].strip()) for g in groups])
                            if not has.any():
                                continue
                            rq_j = budget_tokens(reranker_rev.tokenizer, [[g[j]] if j < len(g) else [""] for g in groups],
                                                 args.rerank_rev_length)
                            top_j = np.where(has[:, None], top, -1)
                            sc = rerank_scores(reranker_rev, rq_j, rerank_products, top_j,
                                               label=f"{label} (review {j + 1})",
                                               cache=args.output / "ce" / f"{label}_rev{j}_{rev_tag}")
                            per[:, :, j] = np.where(has[:, None] & (top >= 0), sc, np.nan)
                        with np.errstate(all="ignore"):
                            mx = np.where(np.isfinite(per).any(axis=2), np.nanmax(per, axis=2), -np.inf)
                            mn = np.where(np.isfinite(per).any(axis=2), np.nanmean(per, axis=2), -np.inf)
                        return (lookup_scores(top, mx, items_full, missing="-inf"),
                                lookup_scores(top, mn, items_full, missing="-inf"))

                    def r2b_scores(queries_tok, items_full, first_scores, label):
                        if reranker2b is None or queries_tok is None:
                            return None
                        top = top_by_score(items_full, first_scores, args.rerank2_topk)
                        sc = rerank_scores(reranker2b, queries_tok, extra_products, top, label=f"{label} (2nd pass b)",
                                           cache=args.output / "ce" / f"{label}_r2b_{r2b_tag}")
                        return lookup_scores(top, sc, items_full, missing="-inf")

                    def r2_scores(queries_tok, items_full, first_scores, label):
                        if reranker2 is None:
                            return None
                        top = top_by_score(items_full, first_scores, args.rerank2_topk)
                        sc = rerank_scores(reranker2, queries_tok, rerank_products, top, label=f"{label} (2nd pass)",
                                           cache=args.output / "ce" / f"{label}_r2_{r2_tag}")
                        return lookup_scores(top, sc, items_full, missing="-inf")

                    # Everything the final stage needs, per part, at the full rerank depth k. Reranker
                    # scores are computed once here; shallower depths (--stage-depths) only read them.
                    ingredients, lin, lin_hits = {}, {}, {}
                    linear_w = dict(stage_weights, **stage_seen)
                    for label, idx, pools_s, z_s, it, gold_s, ces_base, first_base in (
                            ("tune", 1, pools_tune, z_tune_s, tune_items, gold_tune, ces_tune, tune_first),
                            ("holdout", 2, pools_hold, z_hold_s, hold_items, gold_hold, ces_hold, hold_first)):
                        z_g = add_meta(pools_s, z_s, stats[idx], gold_fit, stats[0])
                        names_g = stage_names + meta_names
                        fn = ["fused"] + names_g + rr_names
                        F_lin = stage_features(it, first_base, pools_s, z_g, ces_base)
                        lin_hits[("real", label)] = hit_mask(it, weighted_scores(it, F_lin, fn, linear_w), gold_s)
                        lin[("real", label)] = float(lin_hits[("real", label)].mean())
                        more = seen_more(pools_s, z_g, names_g, it, gold_fit)
                        it_u = candidates(it, more, k)
                        ces_u = score_all(rerank_queries[idx], extra_queries[idx] if extra else None, it_u, label)
                        ingredients[("real", label)] = dict(
                            pools=pools_s, z=z_g, names=names_g, base=it, more=more, items_full=it_u,
                            ces_full=ces_u, gold=gold_s, known=gold_fit, known_rows=fit, ctx=q_ctx[idx], groups=review_groups[idx],
                            r2_full=r2_scores(rerank_queries[idx], it_u, ces_u[0], label),
                            r2b_full=r2b_scores(extra_queries[idx] if extra else None, it_u, ces_u[0], label),
                            r2c_full=r2c_scores(review_groups[idx], c_queries[idx] if c_queries else None, it_u,
                                                ces_u[0], label),
                            rev_full=rev_scores(review_groups[idx], it_u, ces_u[0], label))
                    for label, px in proxy.items():
                        idx = 1 if label == "tune" else 2
                        rows = splits[idx]
                        known = np.concatenate([gold_fit, px["gold"]])
                        known_stats = np.concatenate([stats[0], review_stats([row["reviews"][3:] for row in rows])])
                        keep = [i for i, n in enumerate(names_px_all) if n != "meta_seen"]
                        names_p = [names_px_all[i] for i in keep] + meta_names
                        z_p = add_meta(px["pools"], px["z"][..., keep], px["stats"], known, known_stats)
                        fn = ["fused"] + names_p + rr_names
                        F_lin = stage_features(px["items"], px["first"], px["pools"], z_p, px["ces"])
                        lin_hits[("seen", label)] = hit_mask(px["items"], weighted_scores(px["items"], F_lin, fn, linear_w),
                                                             px["gold"])
                        lin[("seen", label)] = float(lin_hits[("seen", label)].mean())
                        rq = budget_tokens(reranker.tokenizer, px["groups"], args.rerank_query_length)
                        rq2 = budget_tokens(extra.tokenizer, px["groups"], args.rerank_query_length) if extra else None
                        ctx_p = query_context([row["reviews"][:3] for row in rows]) if use_ctx else None
                        more = seen_more(px["pools"], z_p, names_p, px["items"], known)
                        it_u = candidates(px["items"], more, k)
                        ces_u = score_all(rq, rq2, it_u, f"proxy_{label}")
                        ingredients[("seen", label)] = dict(
                            pools=px["pools"], z=z_p, names=names_p, base=px["items"], more=more, items_full=it_u,
                            ces_full=ces_u, gold=px["gold"], known=known, known_rows=fit + rows, ctx=ctx_p, groups=px["groups"],
                            r2_full=r2_scores(rq, it_u, ces_u[0], f"proxy_{label}"),
                            r2b_full=r2b_scores(rq2, it_u, ces_u[0], f"proxy_{label}"),
                            r2c_full=r2c_scores(px["groups"], None, it_u, ces_u[0], f"proxy_{label}"),
                            rev_full=rev_scores(px["groups"], it_u, ces_u[0], f"proxy_{label}"))
                        if u_share > 0:
                            # the same proxy queries with nothing known about their gold: 3-review
                            # queries of both kinds, so the number of reviews tells nothing
                            z_u = add_meta(px["pools"], px["z"][..., keep], px["stats"], gold_fit, stats[0])
                            more_u = seen_more(px["pools"], z_u, names_p, px["items"], gold_fit)
                            it_v = candidates(px["items"], more_u, k)
                            ces_v = score_all(rq, rq2, it_v, f"proxy_{label}")
                            ingredients[("unseen", label)] = dict(
                                pools=px["pools"], z=z_u, names=names_p, base=px["items"], more=more_u, items_full=it_v,
                                ces_full=ces_v, gold=px["gold"], known=gold_fit, known_rows=fit, ctx=ctx_p, groups=px["groups"],
                                r2_full=r2_scores(rq, it_v, ces_v[0], f"proxy_{label}"),
                                r2b_full=r2b_scores(rq2, it_v, ces_v[0], f"proxy_{label}"),
                                r2c_full=r2c_scores(px["groups"], None, it_v, ces_v[0], f"proxy_{label}"),
                                rev_full=rev_scores(px["groups"], it_v, ces_v[0], f"proxy_{label}"))

                    def make_part(ing, d, m, with_extra):
                        """Final-stage inputs of one part at depth d with the top m training-product
                        candidates (+ stage_extra features)."""
                        more = ing["more"][:, :m] if ing["more"] is not None and m > 0 else None
                        it = candidates(ing["base"], more, d)
                        first = pool_values(ing["pools"], weighted_scores(ing["pools"], ing["z"], ing["names"], weights), it)
                        fn = ["fused"] + ing["names"] + rr_names
                        F = stage_features(it, first, ing["pools"], ing["z"],
                                           [lookup_scores(ing["items_full"], c, it) for c in ing["ces_full"]])
                        X = stage_matrix(F, fn, it, ing["known"], ing["ctx"])
                        if with_extra:
                            X = np.concatenate([X, stage_extra(F, fn, it)], axis=2)
                        if text_matcher is not None:
                            X = np.concatenate([X, text_matcher.features(ing["groups"], it)], axis=2)
                        if text_matcher2 is not None:
                            X = np.concatenate([X, text_matcher2.features(ing["groups"], it)], axis=2)
                        alt = None
                        if seen_rev is not None:
                            ref_ = seenrev_ref(ing["known"], ing["known_rows"])
                            col0 = X.shape[2]
                            X = np.concatenate([X, seen_rev.features(ing["groups"], it, ref_)], axis=2)
                            if args.stage_seenrev_qens and max(len(g) for g in ing["groups"]) > seen_rev.query_reviews:
                                # query-subsampling ensemble: the same features from each 3-review subset
                                # of the query; trained on the first subset, scores averaged over all
                                alt = {"alt_cols": slice(col0, X.shape[2]),
                                       "alt": [seen_rev.features(g, it, ref_) for g in review_subsets(
                                           ing["groups"], seen_rev.query_reviews, args.stage_seenrev_qens)]}
                        if ing.get("r2_full") is not None:
                            X = np.concatenate([X, second_pass_features(
                                lookup_scores(ing["items_full"], ing["r2_full"], it))], axis=2)
                        if ing.get("r2b_full") is not None:
                            X = np.concatenate([X, second_pass_features(
                                lookup_scores(ing["items_full"], ing["r2b_full"], it))], axis=2)
                        if ing.get("r2c_full") is not None:
                            X = np.concatenate([X, second_pass_features(
                                lookup_scores(ing["items_full"], ing["r2c_full"], it))], axis=2)
                        if ing.get("rev_full") is not None:
                            X = np.concatenate([X] + [second_pass_features(lookup_scores(ing["items_full"], v, it))
                                                      for v in ing["rev_full"]], axis=2)
                        return dict({"items": it, "gold": ing["gold"], "X": X}, **(alt or {}))

                    def J(r_real, r_seen):
                        return (1 - sf) * r_real + sf * r_seen

                    has_u = ("unseen", "tune") in ingredients

                    def share(kind):
                        if kind == "seen":
                            return sf
                        return (1 - sf) * ((1 - u_share) if kind == "real" else u_share) if has_u else (1 - sf)

                    def fmt(r):
                        extra_u = f", unseen {r['unseen']:.4f}" if "unseen" in r else ""
                        return f"{J(r['real'], r['seen']):.4f} [real {r['real']:.4f}, seen {r['seen']:.4f}{extra_u}]"

                    # Grid: candidate depth x training-product candidates x final-stage variant, each judged
                    # by 5-fold CV on tune; the first configuration is the baseline. Holdout is reported for
                    # every configuration but never used to choose.
                    depths = args.stage_depths or [k]
                    seens = args.stage_seen or [M + T]
                    configs = [(d, m, v) for d in depths for m in seens for v in args.stage_variants]

                    def name(c):  # key in stage_hits.npz / metrics.json (v10 format when one seen value)
                        return f"d{c[0]}_{c[2]}" if len(seens) == 1 else f"d{c[0]}_m{c[1]}_{c[2]}"

                    def text(c):
                        return f"depth {c[0]} {c[2]}" if len(seens) == 1 else f"depth {c[0]} seen {c[1]} {c[2]}"

                    fold = np.random.default_rng(SEED).permutation(len(gold_tune)) % 5
                    results, ceilings = {}, {}
                    log(f"Learned final stage: 5-fold cross-validation on tune, {len(configs)} configuration(s) "
                        f"(depths {depths} x training-product candidates {seens} x variants {args.stage_variants})...")
                    for d in depths:
                        for m in seens:
                            built = {}
                            for v in args.stage_variants:
                                c = (d, m, v)
                                cfg, use_x = parse_stage_variant(v)
                                cfg = dict(cfg, seed=args.stage_seed)
                                if use_x not in built:
                                    built[use_x] = {key: make_part(ing, d, m, use_x) for key, ing in ingredients.items()}
                                parts = built[use_x]
                                if (d, m) not in ceilings:
                                    ceilings[(d, m)] = {f"{a}_{b}": float(np.mean((p["items"] == p["gold"][:, None]).any(1)))
                                                        for (a, b), p in parts.items()}
                                    where = f"depth {d}" if len(seens) == 1 else f"depth {d}, seen {m}"
                                    log(f"Gold within the final-stage candidates ({where}): " + ", ".join(
                                        f"{key.replace('_', ' ')} {cc:.4f}" for key, cc in ceilings[(d, m)].items()))
                                began = time.time()
                                try:
                                    res = evaluate_stage(parts, cfg, fold, share,
                                                         keep_models=args.dump_final_scores)
                                except ImportError as error:
                                    log(f"Final-stage config {text(c)}: skipped ({error}; pip install lightgbm)")
                                    continue
                                results[c] = res
                                log(f"Final-stage config {text(c)}: tune(CV) J {fmt(res['cv'])}; "
                                    f"holdout J {fmt(res['holdout'])} ({time.time() - began:.0f}s)")
                            del built
                    if not results:
                        raise RuntimeError("no final-stage configuration could be evaluated")
                    baseline = next(c for c in configs if c in results)
                    j_cv = {c: J(r["cv"]["real"], r["cv"]["seen"]) for c, r in results.items()}
                    best = max(j_cv, key=j_cv.get)
                    chosen = best if j_cv[best] >= j_cv[baseline] + args.stage_variant_min_gain else baseline
                    for c, r in results.items():
                        if c != baseline:
                            cmp = {a: paired(h, results[baseline]["holdout_hits"][a]) for a, h in r["holdout_hits"].items()}
                            log(f"  holdout, {text(c)} vs baseline {text(baseline)} (queries won/lost, "
                                f"sign test): " + "; ".join(f"{a} +{w}/-{l} p={p:.3f}" for a, (w, l, p) in cmp.items()))
                    log(f"Final-stage configuration chosen on tune(CV): {text(chosen)} "
                        f"(best {text(best)} J {j_cv[best]:.4f} vs baseline {text(baseline)} J {j_cv[baseline]:.4f}, "
                        f"needs +{args.stage_variant_min_gain})")
                    if args.dump_final_scores:
                        pp_val = {"models": results[chosen]["models"], "val": results[chosen]["val"],
                                  "gold_fit": np.asarray(gold_fit), "gold_all": np.asarray(gold_all)}
                    for r in results.values():
                        r.pop("models", None)
                    hits_file = {f"linear_{a}_{b}": h for (a, b), h in lin_hits.items()}
                    for c, r in results.items():
                        hits_file.update({f"{name(c)}_{a}_holdout": h for a, h in r["holdout_hits"].items()})
                        hits_file.update({f"{name(c)}_{a}_tunecv": h for a, h in r["cv_hits"].items()})
                    np.savez(args.output / "stage_hits.npz", **hits_file)
                    if args.ar_dump:
                        if [r["query_id"] for r in hold] != [r["query_id"] for r in bench.splits(train)[2]]:
                            raise ValueError("holdout split differs from autoresearch/bench.py")
                        ar_aux.update({"tune_cv_J": j_cv[chosen], "baseline_tune_cv_J": j_cv[baseline],
                                       "chosen_depth": chosen[0], "chosen_seen": chosen[1],
                                       "chosen_variant": args.stage_variants.index(chosen[2]),
                                       "linear_tune_J": J(lin[("real", "tune")], lin[("seen", "tune")]),
                                       "n_configs": len(results)})
                        for c, r in results.items():
                            ar_aux[f"cfg.{name(c)}.tune_J"] = j_cv[c]
                        for key, cc in ceilings[chosen[:2]].items():
                            ar_aux[f"ceiling.{key}"] = cc
                        # where the gold product ends up (numbers only): R@k per part, and real R@10 by
                        # review-length quartile (total characters of the 5 reviews)
                        for part, ranks in results[chosen]["holdout_rank"].items():
                            for kk in (1, 3, 5, 10, 20, 30, 50, 100):
                                ar_aux[f"rank.{part}.r{kk}"] = float(np.mean(ranks <= kk))
                        lengths = np.array([sum(len(x) for x in g) for g in review_groups[2]])
                        quart = np.digitize(lengths, np.quantile(lengths, [0.25, 0.5, 0.75]))
                        real_hit = results[chosen]["holdout_hits"]["real"]
                        for qq in range(4):
                            ar_aux[f"real_r10_len_q{qq + 1}"] = float(real_hit[quart == qq].mean())
                        if args.ar_analysis:
                            import analysis
                            res_c = results[chosen]
                            for part in ("real", "seen", "unseen"):
                                rep_ = analysis.stage_report(ingredients[(part, "holdout")], weights,
                                                             res_c["holdout_rank"][part])
                                if part != "real":  # keep within the 400-number firewall limit
                                    rep_.pop("corr", None)
                                    rep_.pop("model_r100", None)
                                ar_aux[f"an.{part}"] = rep_
                            use_x = parse_stage_variant(chosen[2])[1]
                            ph = {kind: make_part(ingredients[(kind, "holdout")], chosen[0], chosen[1], use_x)
                                  for kind in ("real", "unseen")}
                            n_all = ph["real"]["X"].shape[2]
                            n_extra = len(analysis.EXTRA_NAMES) if use_x else 0
                            n_text = len(analysis.TEXT_NAMES) if text_matcher is not None else 0
                            n_r2 = 4 if ingredients[("real", "holdout")].get("r2_full") is not None else 0
                            n_r2c = 4 if ingredients[("real", "holdout")].get("r2c_full") is not None else 0
                            n_base = n_all - n_extra - n_text - n_r2 - n_r2c
                            if text_matcher2 is None and seen_rev is None and not args.rerank2b and not args.rerank_rev:
                                ar_aux["an.probe"] = analysis.length_probe(
                                    ph["real"], ph["unseen"],
                                    analysis.feature_groups(n_base, n_extra, n_text, n_r2, n_r2c),
                                    analysis.column_names(n_base, n_extra, n_text, n_r2, n_r2c))
                            ar_aux["an.bias"] = analysis.known_bias(ph["real"], ph["unseen"],
                                                                    res_c["holdout_scores"]["real"],
                                                                    res_c["holdout_scores"]["unseen"], gold_fit)
                            ar_aux["an.dup_real"] = analysis.duplicate_top1(
                                np.asarray(res_c["holdout_top"]["real"])[:, 0], ingredients[("real", "holdout")]["gold"])
                            log("Bottleneck analysis added to the autoresearch numbers")
                        ar_dump_preds(args.ar_dump, hold, results[chosen]["holdout_top"], item_ids, ar_aux)

                    cv, hold_r = results[chosen]["cv"], results[chosen]["holdout"]
                    g_r, g_s = cv["real"], cv["seen"]
                    h_r, h_s = hold_r["real"], hold_r["seen"]
                    if "unseen" in cv:
                        log(f"Learned final stage on proxy queries with unknown gold: tune(CV) {cv['unseen']:.4f}, "
                            f"holdout {hold_r['unseen']:.4f}")
                    l_t = (lin[("real", "tune")], lin[("seen", "tune")])
                    l_h = (lin[("real", "holdout")], lin[("seen", "holdout")])
                    use_gbdt = J(g_r, g_s) >= J(*l_t) + args.rerank_weights_min_gain
                    rerank_info["gbdt"] = {
                        "seen_candidates": chosen[1], "depth": chosen[0], "variant": chosen[2], "label": name(chosen),
                        "baseline": {"depth": baseline[0], "seen_candidates": baseline[1], "variant": baseline[2],
                                     "label": name(baseline)},
                        "tune_cv": {"J": J(g_r, g_s), "real": g_r, "proxy_seen": g_s},
                        "tune_linear": {"J": J(*l_t), "real": l_t[0], "proxy_seen": l_t[1]},
                        "holdout": {"J": J(h_r, h_s), "real": h_r, "proxy_seen": h_s},
                        "holdout_linear": {"J": J(*l_h), "real": l_h[0], "proxy_seen": l_h[1]},
                        "recall_ceiling": ceilings[chosen[:2]],
                        "proxy_unseen": {"tune_cv": cv.get("unseen"), "holdout": hold_r.get("unseen")},
                        "configs": {name(c): {"tune_cv": dict(r["cv"], J=j_cv[c]),
                                              "holdout": dict(r["holdout"], J=J(r["holdout"]["real"], r["holdout"]["seen"]))}
                                    for c, r in results.items()},
                        "query_context": bool(use_ctx), "proxy_unseen_share": u_share,
                        "used": bool(use_gbdt)}
                    log(f"Learned final stage J (= {1 - sf:.2f} x real + {sf:.2f} x proxy seen, all proxy queries seen; "
                        f"{text(chosen)}): "
                        f"tune(CV) {J(g_r, g_s):.4f} [real {g_r:.4f}, seen {g_s:.4f}] vs linear {J(*l_t):.4f} "
                        f"[real {l_t[0]:.4f}, seen {l_t[1]:.4f}]; holdout {J(h_r, h_s):.4f} [real {h_r:.4f}, "
                        f"seen {h_s:.4f}] vs linear {J(*l_h):.4f} [real {l_h[0]:.4f}, seen {l_h[1]:.4f}] -> "
                        f"{'used' if use_gbdt else 'not used'}")

                    def refit(c):
                        cfg, use_x = parse_stage_variant(c[2])
                        cfg = dict(cfg, seed=args.stage_seed)
                        parts = {key: make_part(ing, c[0], c[1], use_x) for key, ing in ingredients.items()}
                        model = StageModel(**cfg).fit([(p["X"], p["items"], p["gold"], share(a) / 2)
                                                       for (a, b), p in parts.items()])
                        return model, {"depth": c[0], "seen": c[1], "variant": c[2], "extra": use_x, "text": text(c)}

                    if use_gbdt:
                        log(f"Refitting the learned final stage ({text(chosen)}) on tune + holdout...")
                        stage_gbdt, stage_choice = refit(chosen)
                        if chosen != baseline:
                            log(f"Refitting the baseline ({text(baseline)}) too: ablation_stage_baseline.csv")
                            stage_base, stage_base_choice = refit(baseline)
                    else:
                        stage_gbdt = None
                    stage_reranker2, stage_r2_tag = reranker2, r2_tag
                    stage_reranker2b, stage_r2b_tag = reranker2b, r2b_tag
                    stage_reranker2c, stage_r2c_tag, stage_c_queries = reranker2c, r2c_tag, c_queries
                    stage_c_products = c_products
                    stage_rev_scores = rev_scores
                    del ingredients
        else:
            log("Reranker never beat the fused ranking on tune: not used.")
            del reranker
            reranker = None
    proxy = None

    if args.diagnose:
        diagnose(args, hold, review_groups[2], gold_hold, pools_hold, z_hold, names_v, weights,
                 category, catalog, lookup, {lookup[r["item_id"]] for r in fit})
    del pools_tune, z_tune, pools_hold, z_hold, val_docs, val_q, fit_q

    metrics = {
        "model": args.model, "init_model": str(args.init_model), "init_full_model": str(args.init_full_model),
        "negatives": args.negatives, "hard_negatives": args.hard_negatives, "epochs": args.epochs,
        "learning_rate": args.learning_rate, "train_batch": args.train_batch,
        "bm25_k1": args.bm25_k1, "bm25_b": args.bm25_b, "category": args.category,
        "best_epoch": best_epoch, "epoch_scores": epoch_scores, "selected_method": selected,
        "fusion_weights": weights, "tune_recall_at_10": tune_scores, "holdout_recall_at_10": hold_scores,
        "reranker": rerank_info, "training_product_channels": seen_info,
        "fit_rows": len(fit), "tune_rows": len(tune), "holdout_rows": len(hold), "quick": args.quick,
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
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
        log(f"The new training round did not beat its starting model on tune: predicting with {final_source}.")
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
    final_tag = slug(final_source) + enc_sfx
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

    full_epochs = (rerank_info.get("epoch", 0) if args.rerank_full_epochs is None
                   else args.rerank_full_epochs)
    if reranker is not None and args.rerank_full and not args.quick and full_epochs > 0:
        # D: the phase-1 recipe again, on all labelled queries (fit + tune + holdout), with negatives
        # mined by the final bi-encoder. It cannot be validated (holdout is now training data), so a
        # sanity gate only checks that training worked: on the (now seen) holdout queries it must not
        # fall below the phase-1 reranker's honest holdout score.
        source = args.rerank_full_from or args.rerank_model
        log(f"Training the final reranker from {source} on all {len(labelled)} labelled queries "
            f"for {full_epochs} epoch(s)...")
        del reranker
        reranker = Reranker(source, device, args)
        dense_negs = mine_model_negatives(train_q, final_docs, gold_all, device,
                                          args.rerank_skip, args.rerank_neg_depth)
        full_negs = [np.unique(np.r_[a, b]) for a, b in
                     zip(mine_negatives(lexical, texts[0] + texts[1] + texts[2], gold_all), dense_negs)]
        del dense_negs
        full_dir_rr = args.output / "reranker_full"
        train_reranker(reranker, rerank_queries[0] + rerank_queries[1] + rerank_queries[2], rerank_products,
                       gold_all, full_negs, args, rng, lambda epoch: reranker.save(full_dir_rr),
                       epochs=full_epochs)
        del full_negs
        ce = rerank_scores(reranker, rerank_queries[2], rerank_products, hold_items, label="holdout (seen)")
        seen_score = recall_at_10(
            top_items(hold_items, combine_rerank(hold_items, ce, hold_first, rerank_info["lambda"])), gold_hold)
        passed = seen_score >= hold_scores["rerank"] - 0.01
        rerank_info.update(full_source=str(source), full_epochs=full_epochs,
                           full_sanity_seen_holdout=seen_score, full_used=bool(passed))
        log(f"Final reranker sanity check (holdout was in its training data, so this is NOT a validation "
            f"score): {seen_score:.4f} vs phase-1 honest holdout {hold_scores['rerank']:.4f} -> "
            f"{'using the final reranker' if passed else 'FAILED: falling back to the phase-1 reranker'}")
        if not passed:
            del reranker
            reranker = make_reranker(args.output / "reranker" if args.rerank_epochs > 0 else args.rerank_model)

    names_test = names + ["neighbor"]
    log("Scoring test queries...")
    pools, z = build_pools(channel_fn(texts[3], base_q[2], test_q, base_docs, final_docs, category,
                                      neighbor),
                           len(test), names_test, checkpoint=args.output / ("pools_test_" + final_tag + cache_suffix(
                               "pools_test", fingerprint(build_pools, zscore_rows, top, LexicalIndex, CategoryModel,
                                                         dense_scores, clean, POOLS_VERSION, args.bm25_k1, args.bm25_b,
                                                         args.category, enc_fp, args.model, str(final_source),
                                                         names_test))),
                           log=log)
    names_test_all = list(names_test)
    if args.meta:
        log("Refitting the era model on all labelled products; review-metadata channels for test...")
        stats_lab = np.concatenate(stats[:3])
        era = EraModel().fit(item_texts, gold_all, stats_lab[:, 0])
        z = append_channel(pools, z, lambda s, e: era.scores(stats[3][s:e, 0]))
        z = append_channel(pools, z, lambda s, e: seen_model.scores(stats[3][s:e], gold_all, stats_lab, n_products))
        names_test_all += ["era", "meta_seen"]
        if args.era_knn:
            era_knn.pred = knn_years(final_docs, gold_all, stats_lab[:, 0], device)
            z = append_channel(pools, z, lambda s, e: era_knn.scores(stats[3][s:e, 0]))
            names_test_all.append("era_knn")
    weights_test = dict(weights, **seen_weights)  # fused ranking (used when there is no reranker)
    log(f"Test fusion weights: {weights_test}")
    preds = method_predictions(pools, z, names_test_all, weights_test)
    if reranker is not None:
        if args.rerank_test_model:
            log(f"Test reranker: {args.rerank_test_model}")
            del reranker
            reranker = make_reranker(args.rerank_test_model)
        test_source = args.rerank_test_model or (
            args.output / "reranker_full" if rerank_info.get("full_used") else
            args.output / "reranker" if args.rerank_epochs > 0 else args.rerank_model)
        # candidates as on tune: fused ranking without the training-product channels
        items, first = top_candidates(pools, weighted_scores(pools, z, names_test_all, weights), args.rerank_depth)
        cache = None if (args.rerank_full and not args.rerank_test_model) else ce_cache("test", test_source)
        ces = [rerank_scores(reranker, rerank_queries[3], rerank_products, items, label="test", cache=cache)]
        preds["rerank"] = top_items(items, combine_rerank(items, ces[0], first, rerank_info["lambda"]))
        if extra is not None:
            ces.append(rerank_scores(extra, extra_queries[3], extra_products, items, label="test (2nd)",
                                     cache=ce_cache("test", args.rerank_extra)))
        F = stage_features(items, first, pools, z, ces)
        feat_names = ["fused"] + names_test_all + rr_names
        if "stage_weights_tuned" in rerank_info:
            preds["rerank_w"] = top_items(items, weighted_scores(items, F, feat_names, rerank_info["stage_weights_tuned"]))
        if selected.startswith("rerank") and any(stage_seen.values()):
            selected = selected + "_seen"
            preds[selected] = top_items(items, weighted_scores(items, F, feat_names, dict(stage_weights, **stage_seen)))
        if stage_gbdt is not None:
            names_g = list(names_test_all)
            for comp, j in META_COMPONENTS.items():
                z = append_channel(pools, z, lambda s, e, j=j: SeenMatch.component_scores(
                    stats[3][s:e], gold_all, stats_lab, n_products, j))
                names_g.append(comp)
            M, T = args.seen_candidates, args.seen_known_candidates
            base = weighted_scores(pools, z, names_g, weights)
            more = None
            if (M > 0 or T > 0) and any(seen_weights.values()):
                more = extra_candidates(pools, weighted_scores(pools, z, names_g, weights_test), items, gold_all, M, T)
            # score every candidate of the full depth once; shallower configurations only read them
            items_full = union_candidates(items, more) if more is not None else items
            ces_full = [rerank_scores(reranker, rerank_queries[3], rerank_products, items_full,
                                      label="test (final stage)", cache=cache)]
            if extra is not None:
                ces_full.append(rerank_scores(extra, extra_queries[3], extra_products, items_full,
                                              label="test (final stage, 2nd)", cache=ce_cache("test", args.rerank_extra)))
            ctx_test = query_context([row["reviews"] for row in test]) if args.stage_query_context else None
            r2_test = None
            if stage_reranker2 is not None and args.rerank2_full:
                # Test only: the same recipe on all labelled queries (fit + tune + holdout), starting from the
                # test-time first reranker, as the bi-encoder and the first reranker do for test. Cannot be
                # measured on holdout (it trains on it); the final stage still reads its scores as z/rank/gap.
                labelled_rq = rerank_queries[0] + rerank_queries[1] + rerank_queries[2]
                init_full = args.rerank2_full_init or args.rerank_test_model or args.rerank_model
                full_dir, full_tag = train_reranker2(init_full, labelled_rq, train_q, final_docs, gold_all, labelled,
                                                     category, (str(final_source), split_fp, "all"), " (all data)")
                del stage_reranker2
                stage_reranker2, stage_r2_tag = make_reranker(full_dir), full_tag
                log(f"Test second pass: reranker trained on all {len(labelled_rq)} labelled queries ({full_tag})")
            if stage_reranker2 is not None:
                top_t = top_by_score(items_full, ces_full[0], args.rerank2_topk)
                sc_t = rerank_scores(stage_reranker2, rerank_queries[3], rerank_products, top_t,
                                     label="test (2nd pass)", cache=args.output / "ce" / f"test_r2_{stage_r2_tag}")
                r2_test = lookup_scores(top_t, sc_t, items_full, missing="-inf")
            rev_test = None
            if stage_rev_scores is not None:
                rev_test = stage_rev_scores(review_groups[3], items_full, ces_full[0], "test")
            r2c_test = None
            if stage_reranker2c is not None:
                top_c = top_by_score(items_full, ces_full[0], args.rerank2_topk)
                sc_c = rerank_scores(stage_reranker2c, stage_c_queries[3], stage_c_products, top_c,
                                     label="test (2nd pass c)", cache=args.output / "ce" / f"test_r2c_{stage_r2c_tag}")
                r2c_test = lookup_scores(top_c, sc_c, items_full, missing="-inf")
            r2b_test = None
            if stage_reranker2b is not None and extra is not None:
                top_b = top_by_score(items_full, ces_full[0], args.rerank2_topk)
                sc_b = rerank_scores(stage_reranker2b, extra_queries[3], extra_products, top_b,
                                     label="test (2nd pass b)", cache=args.output / "ce" / f"test_r2b_{stage_r2b_tag}")
                r2b_test = lookup_scores(top_b, sc_b, items_full, missing="-inf")

            def stage_inputs(choice):
                items_g = items[:, :choice["depth"]]
                if more is not None and choice["seen"] > 0:
                    items_g = union_candidates(items_g, more[:, :choice["seen"]])
                fn = ["fused"] + names_g + rr_names
                F_g = stage_features(items_g, pool_values(pools, base, items_g), pools, z,
                                     [lookup_scores(items_full, c, items_g) for c in ces_full])
                X_g = stage_matrix(F_g, fn, items_g, gold_all, ctx_test)
                if choice["extra"]:
                    X_g = np.concatenate([X_g, stage_extra(F_g, fn, items_g)], axis=2)
                if text_matcher is not None:
                    X_g = np.concatenate([X_g, text_matcher.features(review_groups[3], items_g)], axis=2)
                if text_matcher2 is not None:
                    X_g = np.concatenate([X_g, text_matcher2.features(review_groups[3], items_g)], axis=2)
                alt_g = None
                if seen_rev is not None:
                    ref_t = seenrev_ref(gold_all, labelled)
                    col0 = X_g.shape[2]
                    X_g = np.concatenate([X_g, seen_rev.features(review_groups[3], items_g, ref_t)], axis=2)
                    if args.stage_seenrev_qens:
                        alt_g = {"alt_cols": slice(col0, X_g.shape[2]),
                                 "alt": [seen_rev.features(g, items_g, ref_t) for g in review_subsets(
                                     review_groups[3], seen_rev.query_reviews, args.stage_seenrev_qens)]}
                if r2_test is not None:
                    X_g = np.concatenate([X_g, second_pass_features(lookup_scores(items_full, r2_test, items_g))], axis=2)
                if r2b_test is not None:
                    X_g = np.concatenate([X_g, second_pass_features(lookup_scores(items_full, r2b_test, items_g))], axis=2)
                if r2c_test is not None:
                    X_g = np.concatenate([X_g, second_pass_features(lookup_scores(items_full, r2c_test, items_g))], axis=2)
                if rev_test is not None:
                    X_g = np.concatenate([X_g] + [second_pass_features(lookup_scores(items_full, v, items_g))
                                                  for v in rev_test], axis=2)
                return dict({"X": X_g, "items": items_g}, **(alt_g or {}))

            def stage_predict(model, choice):
                inp = stage_inputs(choice)
                return top_items(inp["items"], ensemble_scores(model, inp))

            log(f"Test final stage: {stage_choice['text']}")
            inp = stage_inputs(stage_choice)
            s_final = ensemble_scores(stage_gbdt, inp)
            s_use = s_final
            if args.postproc != "none":
                s_use = postprocess(inp["items"], s_final, n_products, args.postproc, args.pp_tau, args.pp_weight)
                changed = (top_items(inp["items"], s_use) != top_items(inp["items"], s_final)).any(axis=1).mean()
                log(f"Post-processing {args.postproc} (tau {args.pp_tau:g}, weight {args.pp_weight:g}) across "
                    f"{len(test)} test queries: top 10 changed for {changed:.1%} of them")
            preds["stage_gbdt"] = top_items(inp["items"], s_use)
            if args.dump_final_scores:
                if pp_val is None:
                    raise RuntimeError("--dump-final-scores needs the learned final stage on tune/holdout")
                ms = pp_val["models"]
                dump = {"test_items": inp["items"], "test_final": s_final,
                        "test_tune": ensemble_scores(ms["tune"], inp),
                        "test_folds": np.mean([ensemble_scores(m, inp) for m in ms["folds"]], axis=0),
                        "gold_fit": pp_val["gold_fit"], "gold_all": pp_val["gold_all"],
                        "item_ids": np.asarray(item_ids, dtype=str),
                        "test_qids": np.asarray([r["query_id"] for r in test], dtype=str),
                        "n_products": np.int64(n_products)}
                for key, v in pp_val["val"].items():
                    dump.update({f"val_{key}_items": v["items"], f"val_{key}_gold": v["gold"],
                                 f"val_{key}_scores": v["scores"]})
                np.savez(args.output / "final_scores.npz", **dump)
                log(f"Saved every final-stage candidate score (test: final, tune model, fold mean; validation) "
                    f"to {args.output / 'final_scores.npz'}")
            del inp
            if stage_base is not None:
                preds["stage_baseline"] = stage_predict(stage_base, stage_base_choice)
            selected = "stage_gbdt"
        share = np.isin(preds[selected][:, 0], gold_all).mean() if selected in preds else float("nan")
        log(f"Final ranking ({selected}): {share:.1%} of top-1 picks are training products")
    for name, rankings in preds.items():
        filename = (f"SMOKE_{name}.csv" if args.quick else
                    f"{args.student_id}_final.csv" if name == selected else f"ablation_{name}.csv")
        save_csv(args.output / filename, test, rankings, item_ids)

    # Kaggle-only variants (cannot be validated locally: tune/holdout gold are never train products)
    if not args.quick:
        base = (weighted_scores(pools, z, names_test_all, weights_test) if selected != "rrf"
                else rrf_scores(pools, z, names_test_all, RRF_WEIGHTS))
        variants = {"variant_dualsoftmax": dual_softmax(pools, base, n_products)}
        for w in args.neighbor_weights:
            with_neighbor = weighted_scores(pools, z, names_test_all, dict(weights_test, neighbor=w))
            variants[f"variant_neighbor_w{w:g}"] = with_neighbor
        for name, scores in variants.items():
            save_csv(args.output / f"{name}.csv", test, top_items(pools, scores), item_ids)
    if args.ar_dump and not args.quick:
        if not (Path(args.ar_dump) / "aux.json").exists():
            raise RuntimeError("--ar-dump needs the learned final stage (--stage-model gbdt) to write predictions")
        shutil.copy(args.output / f"{args.student_id}_final.csv", Path(args.ar_dump) / "test_final.csv")
        aux = json.loads((Path(args.ar_dump) / "aux.json").read_text())
        aux.update({"runtime_s": round(time.time() - run_began, 1), "n_test": len(test)})
        if args.ar_analysis:
            import analysis
            with open(args.output / f"{args.student_id}_final.csv", newline="", encoding="utf-8") as fh:
                top1 = [r[1] for r in list(csv.reader(fh))[1:] if r]
            aux.update({f"an.dup_test.{k}": v for k, v in analysis.duplicate_top1(top1).items()})
        (Path(args.ar_dump) / "aux.json").write_text(json.dumps(aux, allow_nan=False))
    metrics.update({"final_model": str(final_source), "selected_method": selected,
                    "reranker": rerank_info, "test_fusion_weights": weights_test,
                    "training_product_channels": seen_info})
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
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
    parser.add_argument("--meta", action="store_true",
                        help="Review-metadata channels: era (product text -> review years) for every product "
                             "and meta_seen (time, helpful votes, rating, verified vs the known reviews) "
                             "for training products, the latter tuned on the proxy split.")
    parser.add_argument("--era-knn", action="store_true",
                        help="Second era estimate from similar labelled products (final stage only; needs --meta).")
    parser.add_argument("--stage-model", choices=("linear", "gbdt"), default="linear",
                        help="gbdt: learned final stage (trees) judged on real + proxy-seen queries.")
    parser.add_argument("--stage-query-context", action="store_true",
                        help="Give the learned final stage the query's review spread (off: it differs between "
                             "5-review real and 3-review proxy queries).")
    parser.add_argument("--proxy-unseen-share", type=float, default=0.5,
                        help="Share of the unseen-gold training weight given to proxy queries with unknown gold.")
    parser.add_argument("--seen-candidates", type=int, default=0,
                        help="Learned final stage: add the top N of the fused ranking with the training-product "
                             "channels to the candidates (they need reranker scores).")
    parser.add_argument("--stage-variants", default="gbdt",
                        help="Learned final stage: comma-separated variants compared by 5-fold CV on tune, the "
                             "first is the baseline. gbdt (v7-v9), gbdt_bag (5 bagged models), lgb_rank "
                             "(LightGBM LambdaMART), lgb_rank_bag; +x adds the stage_extra features.")
    parser.add_argument("--stage-depths", default=None,
                        help="Learned final stage: comma-separated candidate depths (<= --rerank-depth) compared "
                             "on tune, e.g. 50,100; the first is the baseline (default: --rerank-depth).")
    parser.add_argument("--seen-known-candidates", type=int, default=0,
                        help="Learned final stage: after the --seen-candidates extras, add this many more "
                             "training products (best under the same ranking) that are not candidates yet.")
    parser.add_argument("--stage-seen", default=None,
                        help="Learned final stage: comma-separated numbers of training-product candidates "
                             "(the first N of the --seen-candidates then --seen-known-candidates extras) "
                             "compared on tune, e.g. 10,20; the first is the baseline (default: all).")
    parser.add_argument("--pool-cache", type=Path, default=None,
                        help="Shared cache for validation encodings and candidate pools (keys include code/setting "
                             "fingerprints); used only when the validation model is not trained in the run.")
    parser.add_argument("--ar-dump", type=Path, default=None,
                        help="Autoresearch harness: write holdout predictions (preds/*.npz), aux.json and "
                             "test_final.csv to this folder for the locked scorer.")
    parser.add_argument("--stage-text", action="store_true",
                        help="Learned final stage: add TextMatcher features (title/text overlap, brand, numbers, colours "
                             "and their gaps to the best candidate) to separate look-alike products.")
    parser.add_argument("--stage-seenrev", action="store_true",
                        help="Learned final stage: rare-word overlap between the query's reviews and the last 2 "
                             "training reviews of training-product candidates (SeenReviewMatcher).")
    parser.add_argument("--stage-seenrev-qrev", type=int, default=0,
                        help="SeenReviewMatcher: use only the first N reviews of every query (3 = the proxy's "
                             "length, so the features cannot reveal the query's review count); 0 = all.")
    parser.add_argument("--rerank2c", default=None,
                        help="An independent second-pass cross-encoder from this model (e.g. microsoft/deberta-v3-base), "
                             "trained with the --rerank2 recipe on its own tokenizer; its scores of the first "
                             "reranker's top --rerank2-topk become extra final-stage features (the ELECTRA second "
                             "pass is kept).")
    parser.add_argument("--rerank2c-group", type=int, default=8)
    parser.add_argument("--rerank2c-lr", type=float, default=2e-5)
    parser.add_argument("--rerank2c-profile", type=int, default=0,
                        help="Train --rerank2c for this many steps only, measure speed / VRAM / loss (and the ELECTRA "
                             "recipe for calibration), write them to aux.json and stop.")
    parser.add_argument("--dump-final-scores", action="store_true",
                        help="Save the raw final-stage score of every candidate (test: final model, tune model, "
                             "fold-model mean; tune out-of-fold and holdout) to <output>/final_scores.npz.")
    parser.add_argument("--postproc", choices=("none", "dsm", "comp"), default="none",
                        help="Test post-processing across all test queries: dsm = soft dual softmax, "
                             "comp = confidence-aware competition (ranking.postprocess).")
    parser.add_argument("--pp-tau", type=float, default=1.0)
    parser.add_argument("--pp-weight", type=float, default=0.0, help="alpha (dsm) or lambda (comp)")
    parser.add_argument("--ar-analysis", action="store_true",
                        help="With --ar-dump: add bottleneck analysis numbers (stage-wise recall, error "
                             "decomposition, model complementarity, review-count probe) to aux.json.")
    parser.add_argument("--stage-seenrev-qens", type=int, default=0,
                        help="With --stage-seenrev-qrev 3: average the final-stage raw scores over this many "
                             "3-review subsets of every 5-review query (10 = all), seenrev features recomputed "
                             "per subset, every other feature fixed; trained on the first subset as in qrev.")
    parser.add_argument("--stage-seenrev-nofrac", action="store_true",
                        help="SeenReviewMatcher: leave out the matched-review share (discrete in 1/review count).")
    parser.add_argument("--stage-text2", action="store_true",
                        help="Learned final stage: add TextMatcher2 features (best single review's overlap, bigrams, "
                             "per-field overlap, model-like tokens).")
    parser.add_argument("--rerank2", action="store_true",
                        help="Second-pass reranker: continue --rerank2-init on fit queries with same-category hard "
                             "negatives; scores the first reranker's top --rerank2-topk; features for the final stage.")
    parser.add_argument("--rerank2-init", default=None, help="Starting reranker (default: --rerank-model).")
    parser.add_argument("--rerank2-dir", type=Path, default=None,
                        help="Folder of the second-pass reranker: loaded if it holds a model, else trained and saved "
                             "there (README: download it to skip ~2.5 h of training).")
    parser.add_argument("--rerank-rev", action="store_true",
                        help="Per-review cross-encoder: trained on (one review, product) pairs, scores each review "
                             "of a query on its own against the top --rerank-rev-topk; max/mean become features.")
    parser.add_argument("--rerank-rev-topk", type=int, default=10)
    parser.add_argument("--rerank-rev-length", type=int, default=128)
    parser.add_argument("--rerank2-more", type=int, default=0,
                        help="Continue the second-pass reranker for this many more 1-epoch rounds (new negatives "
                             "mined the same way; each round is cached).")
    parser.add_argument("--rerank2b", action="store_true",
                        help="Also a second-pass reranker trained from --rerank-extra (same recipe); its scores on the "
                             "first reranker's top --rerank2-topk become more final-stage features.")
    parser.add_argument("--rerank2-full", action="store_true",
                        help="Test only: retrain the second-pass reranker on all labelled queries, starting from "
                             "--rerank2-full-init (default: --rerank-test-model).")
    parser.add_argument("--rerank2-full-init", default=None)
    parser.add_argument("--rerank2-topk", type=int, default=30)
    parser.add_argument("--rerank2-group", type=int, default=16)
    parser.add_argument("--rerank2-batch", type=int, default=4)
    parser.add_argument("--rerank2-epochs", type=int, default=1)
    parser.add_argument("--rerank2-lr", type=float, default=1e-5)
    parser.add_argument("--rerank2-neg-depth", type=int, default=50)
    parser.add_argument("--rerank2-neg-source", choices=["dense", "mix", "rerank"], default="dense",
                        help="second-pass negatives: bi-encoder same-category (dense), or the first reranker's "
                             "top-scored ones first (mix: top --rerank2-neg-rerank, then dense; rerank: all)")
    parser.add_argument("--rerank2-neg-pool", type=int, default=20)
    parser.add_argument("--rerank2-neg-rerank", type=int, default=8)
    parser.add_argument("--stage-seed", type=int, default=SEED,
                        help="Seed of the learned final stage (vary only to measure seed noise).")
    parser.add_argument("--stage-variant-min-gain", type=float, default=0.003,
                        help="Tune(CV) J gain over the baseline configuration needed to choose another one.")
    parser.add_argument("--rerank-weights", action="store_true",
                        help="Tune a weight per channel and reranker in the final stage (not only lambda).")
    parser.add_argument("--rerank-weights-min-gain", type=float, default=0.005,
                        help="Tune gain over the lambda combination needed to keep --rerank-weights.")
    parser.add_argument("--rerank-extra", type=Path, default=None,
                        help="A second trained reranker (e.g. the v3b MiniLM) added in the final stage.")
    parser.add_argument("--rerank-test-model", type=Path, default=None,
                        help="Reranker for test predictions (e.g. a saved reranker_full); skips --rerank-full.")
    parser.add_argument("--rerank-bf16", action="store_true",
                        help="Score with bfloat16 reranker weights (inference-only runs).")
    parser.add_argument("--rerank-full", action="store_true",
                        help="After selection, continue training the reranker on all labelled queries.")
    parser.add_argument("--rerank-full-from", default=None,
                        help="Starting point for --rerank-full (default: --rerank-model).")
    parser.add_argument("--rerank-full-epochs", type=int, default=None,
                        help="Epochs for --rerank-full (default: the epoch selected on tune).")
    parser.add_argument("--neighbor", action="store_true",
                        help="Add the training-review channel with its weight tuned on a proxy split.")
    parser.add_argument("--seen-fraction", type=float, default=0.46,
                        help="Share of proxy queries whose gold has known training reviews (test estimate).")
    parser.add_argument("--neighbor-weight", type=float, default=None,
                        help="Fix the training-review channel weight instead of tuning it on the proxy.")
    parser.add_argument("--neighbor-min-gain", type=float, default=0.005,
                        help="Minimum proxy tune gain needed to use the training-review channel.")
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
    if args.rerank_bf16 and (args.rerank_epochs > 0 or args.rerank_full):
        parser.error("--rerank-bf16 is for scoring only (use --rerank-epochs 0 without --rerank-full).")
    if (args.era_knn or args.stage_model == "gbdt") and not args.meta:
        parser.error("--era-knn and --stage-model gbdt need --meta.")
    if args.rerank_test_model and args.rerank_full:
        parser.error("--rerank-test-model replaces --rerank-full: use one of them.")
    if args.rerank_epochs < 0 or not 0 <= args.seen_fraction <= 1:
        parser.error("--rerank-epochs must be >= 0 and --seen-fraction in [0, 1].")
    if args.rerank_group < 2 or args.rerank_depth < 10:
        parser.error("--rerank-group must be >= 2 and --rerank-depth >= 10.")
    if args.mine_depth <= args.mine_skip:
        parser.error("--mine-depth must be larger than --mine-skip.")
    args.stage_variants = [v.strip() for v in args.stage_variants.split(",") if v.strip()]
    try:
        for v in args.stage_variants:
            parse_stage_variant(v)
        if args.stage_depths is not None:
            args.stage_depths = [int(d) for d in args.stage_depths.split(",") if d.strip()]
        if args.stage_seen is not None:
            args.stage_seen = [int(m) for m in args.stage_seen.split(",") if m.strip()]
    except ValueError as error:
        parser.error(str(error))
    if not args.stage_variants or len(set(args.stage_variants)) != len(args.stage_variants):
        parser.error("--stage-variants needs distinct variant names.")
    if args.stage_depths is not None and (not args.stage_depths or len(set(args.stage_depths)) != len(args.stage_depths)
                                          or min(args.stage_depths) < 10 or max(args.stage_depths) > args.rerank_depth):
        parser.error("--stage-depths must be distinct values between 10 and --rerank-depth.")
    if args.stage_seen is not None and (not args.stage_seen or len(set(args.stage_seen)) != len(args.stage_seen)
                                        or min(args.stage_seen) < 0
                                        or max(args.stage_seen) > args.seen_candidates + args.seen_known_candidates):
        parser.error("--stage-seen must be distinct values between 0 and --seen-candidates + --seen-known-candidates.")
    if any(parse_stage_variant(v)[0]["kind"] == "lambdarank" for v in args.stage_variants):
        try:
            import lightgbm  # noqa: F401
        except ImportError:
            print("WARNING: lightgbm is not installed; lgb_rank variants will be skipped (pip install lightgbm)",
                  flush=True)
    with threadpool_limits(limits=args.threads):
        run(args)


if __name__ == "__main__":
    main()
