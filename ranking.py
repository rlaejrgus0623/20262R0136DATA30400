"""CPU-side ranking: lexical index, category model, candidate pools, score fusion, assignment.

Kept free of torch so it can be tested without a GPU. retrieval.py supplies the dense scores.
"""
import html
import re
import resource
import time

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import KFold

SEED = 42


# ----------------------------------------------------------------------------- text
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
    """Indices of the `count` highest scores, best first. Returns a copy, never a view
    (a view of a 50k-element argsort kept per query exhausted 30 GB of RAM in v1)."""
    count = min(count, len(scores))
    if count < len(scores):
        part = np.argpartition(-scores, count - 1)[:count]
    else:
        part = np.arange(len(scores))
    return part[np.argsort(-scores[part], kind="stable")].copy()


# ----------------------------------------------------------------------------- lexical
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


def mine_negatives(lexical, text, gold, count=8):
    result = []
    for start in range(0, len(text), 32):
        block = lexical.word_scores(text[start:start + 32])
        for scores, correct in zip(block, gold[start:start + 32]):
            scores[correct] = -np.inf
            result.append(top(scores, min(count, len(scores) - 1)))
    return result


# ----------------------------------------------------------------------------- category
class CategoryModel:
    """P(category | reviews) and P(category | product metadata), combined into a score
    log(P_query . P_item). The catalog has no categories, but training rows do, so a
    metadata classifier labels every product. Labelled products get out-of-fold
    predictions: using their true label would make them look more certain than
    unlabelled products and push them up for every query."""

    def __init__(self, alpha=2e-6, top_items=5, folds=5, max_features=200_000):
        self.alpha, self.top_items, self.folds, self.max_features = alpha, top_items, folds, max_features

    def _clf(self):
        return SGDClassifier(loss="log_loss", alpha=self.alpha, max_iter=30, tol=1e-4,
                             n_jobs=-1, random_state=SEED)

    def _vectorizer(self):
        return TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2,
                               max_features=self.max_features, stop_words="english",
                               dtype=np.float32)

    def fit(self, query_texts, query_labels, item_texts, item_labels):
        """item_labels: {catalog index: category} for products with a known category."""
        self.classes = sorted(set(query_labels) | set(item_labels.values()))
        c2i = {c: i for i, c in enumerate(self.classes)}
        n_items, n_classes = len(item_texts), len(self.classes)

        x_items = self._vectorizer().fit_transform(item_texts)
        rows = np.asarray(sorted(item_labels), dtype=np.int64)
        y_items = np.asarray([c2i[item_labels[r]] for r in rows])
        probs = np.zeros((n_items, n_classes), dtype=np.float32)
        model = self._clf().fit(x_items[rows], y_items)
        probs[:, model.classes_] = model.predict_proba(x_items)
        if len(rows) >= 2 * self.folds:
            for fit_idx, out_idx in KFold(self.folds, shuffle=True, random_state=SEED).split(rows):
                fold = self._clf().fit(x_items[rows[fit_idx]], y_items[fit_idx])
                probs[rows[out_idx]] = 0.0
                probs[np.ix_(rows[out_idx], fold.classes_)] = fold.predict_proba(x_items[rows[out_idx]])
        keep = np.argsort(-probs, axis=1)[:, : self.top_items]
        sparse = np.zeros_like(probs)
        np.put_along_axis(sparse, keep, np.take_along_axis(probs, keep, axis=1), axis=1)
        self.item_probs = sparse / np.maximum(sparse.sum(axis=1, keepdims=True), 1e-9)

        self.query_vectorizer = self._vectorizer()
        x_query = self.query_vectorizer.fit_transform(query_texts)
        self.query_model = self._clf().fit(x_query, [c2i[c] for c in query_labels])
        return self

    def query_probs(self, texts):
        probs = np.zeros((len(texts), len(self.classes)), dtype=np.float32)
        probs[:, self.query_model.classes_] = self.query_model.predict_proba(
            self.query_vectorizer.transform(texts))
        return probs

    def scores(self, texts):
        return np.log(1e-4 + self.query_probs(texts) @ self.item_probs.T).astype(np.float32)


# ----------------------------------------------------------------------------- pools
def zscore_rows(scores):
    """Per-query z-score over the catalog; non-finite entries (e.g. products a channel
    does not cover) become 0, i.e. 'average' for that channel."""
    finite = np.isfinite(scores)
    filled = np.where(finite, scores, np.nan)
    mean = np.nanmean(filled, axis=1, keepdims=True)
    std = np.nanstd(filled, axis=1, keepdims=True) + 1e-6
    return np.where(finite, (scores - mean) / std, 0.0).astype(np.float32)


def build_pools(channel_fn, n_queries, names, per_channel=100, chunk=2000, block=32,
                checkpoint=None, log=print):
    """Candidate pool per query = union of every channel's top `per_channel` products.
    channel_fn(start, stop) -> {name: (rows, n_products) scores}. Returns pools (n, P) int32
    (-1 = padding) and Z (n, P, channels) float16 with per-query z-scores. With `checkpoint`
    (a folder) every `chunk` queries is saved and reused, so an interrupted run resumes."""
    width = per_channel * len(names)
    pools = np.full((n_queries, width), -1, dtype=np.int32)
    z_all = np.zeros((n_queries, width, len(names)), dtype=np.float16)
    if checkpoint is not None:
        checkpoint.mkdir(parents=True, exist_ok=True)
    began = time.time()
    for c_start in range(0, n_queries, chunk):
        c_stop = min(c_start + chunk, n_queries)
        saved = checkpoint / f"pools_{c_start:06d}_{c_stop:06d}.npz" if checkpoint else None
        if saved is not None and saved.exists():
            part = np.load(saved)
            pools[c_start:c_stop], z_all[c_start:c_stop] = part["pools"], part["z"]
            log(f"Pools {c_stop}/{n_queries}: loaded saved chunk")
            continue
        for start in range(c_start, c_stop, block):
            stop = min(start + block, c_stop)
            raw = channel_fn(start, stop)
            zs = [zscore_rows(raw[name]) for name in names]
            for r in range(stop - start):
                cands = np.unique(np.concatenate([
                    top(np.where(np.isfinite(raw[name][r]), z[r], -np.inf), per_channel)
                    for name, z in zip(names, zs)
                ]))
                pools[start + r, : len(cands)] = cands
                z_all[start + r, : len(cands)] = np.stack([z[r, cands] for z in zs], axis=1)
        if saved is not None:
            np.savez(saved, pools=pools[c_start:c_stop], z=z_all[c_start:c_stop])
        if n_queries > 5000:
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
            log(f"Pools {c_stop}/{n_queries} ({time.time() - began:.0f}s, peak RAM {peak:.1f} GB)")
    return pools, z_all


# ----------------------------------------------------------------------------- fusion
def weighted_scores(pools, z, names, weights):
    s = sum(weights.get(name, 0.0) * z[..., i].astype(np.float32) for i, name in enumerate(names))
    return np.where(pools >= 0, s, -np.inf)


def rrf_scores(pools, z, names, weights, depth=100, k=60):
    """Reciprocal rank fusion inside the pool (v1's method). A product's rank in a channel
    is exact for that channel's top `depth`, which the pool always contains."""
    s = np.zeros(pools.shape, dtype=np.float32)
    valid = pools >= 0
    for i, name in enumerate(names):
        if not weights.get(name):
            continue
        zc = np.where(valid, z[..., i].astype(np.float32), -np.inf)
        order = np.argsort(-zc, axis=1, kind="stable")[:, :depth]
        rows = np.arange(len(pools))[:, None]
        s[rows, order] += weights[name] / (k + np.arange(1, order.shape[1] + 1))
    return np.where(valid, s, -np.inf)


def top_items(pools, scores, k=10):
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(pools, order, axis=1)


def recall_at_10(predicted, gold):
    return float(np.any(predicted[:, :10] == gold[:, None], axis=1).mean())


def tune_weights(pools, z, names, gold, start, grid=(0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3),
                 rounds=3, log=print):
    """Coordinate ascent on Recall@10 over per-channel weights."""
    weights = dict(start)
    best = recall_at_10(top_items(pools, weighted_scores(pools, z, names, weights)), gold)
    for r in range(rounds):
        improved = False
        for name in names:
            for value in grid:
                trial = dict(weights, **{name: float(value)})
                if not any(trial.values()):
                    continue
                score = recall_at_10(top_items(pools, weighted_scores(pools, z, names, trial)), gold)
                if score > best + 1e-9:
                    best, weights, improved = score, trial, True
        log(f"  weight tuning round {r + 1}: R@10={best:.4f} {weights}")
        if not improved:
            break
    return weights, best


# ----------------------------------------------------------------------------- assignment
def dual_softmax(pools, scores, n_products, tau=1.0, alpha=1.0):
    """Combine log P(product | query) with log P(query | product) across all queries.
    Helps only if different test queries rarely share a gold product (unverified: check on
    Kaggle). A product that another query wants much more strongly is pushed down."""
    valid = (pools >= 0) & np.isfinite(scores)
    s = np.where(valid, scores, np.nan)
    z = (s - np.nanmean(s, axis=1, keepdims=True)) / (np.nanstd(s, axis=1, keepdims=True) + 1e-6)
    rows, cols = np.nonzero(valid)
    e = z[rows, cols] / tau
    items = pools[rows, cols]

    def logsumexp_by(index, size):
        peak = np.full(size, -np.inf)
        np.maximum.at(peak, index, e)
        peak[~np.isfinite(peak)] = 0.0
        total = np.zeros(size)
        np.add.at(total, index, np.exp(e - peak[index]))
        return peak + np.log(np.maximum(total, 1e-300))

    combined = (e - logsumexp_by(rows, len(pools))[rows]
                + alpha * (e - logsumexp_by(items, n_products)[items]))
    out = np.full(pools.shape, -np.inf, dtype=np.float64)
    out[rows, cols] = combined
    return out


# ----------------------------------------------------------------------------- diagnostics
def gold_ranks(pools, scores, gold):
    """1-based rank of the gold product under `scores`; inf if it is not in the pool."""
    order = np.argsort(-scores, axis=1, kind="stable")
    ranked = np.take_along_axis(pools, order, axis=1)
    hit = ranked == gold[:, None]
    return np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, np.inf)


def rank_report(ranks, ks=(1, 5, 10, 20, 30, 50, 100)):
    report = {f"R@{k}": float(np.mean(ranks <= k)) for k in ks}
    report["in_pool"] = float(np.mean(np.isfinite(ranks)))
    bins = [(1, 1), (2, 5), (6, 10), (11, 30), (31, 50), (51, 100), (101, np.inf)]
    report["rank_histogram"] = {
        (f"{a}" if a == b else f"{a}-{int(b) if np.isfinite(b) else 'inf'}"): float(np.mean((ranks >= a) & (ranks <= b)))
        for a, b in bins}
    report["rank_histogram"]["not_in_pool"] = float(np.mean(~np.isfinite(ranks)))
    return report


# ----------------------------------------------------------------------------- reranking
def top_candidates(pools, scores, k):
    """Top-k products of each query under `scores`: (items (n,k) with -1 padding, their scores)."""
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    items = np.take_along_axis(pools, order, axis=1).astype(np.int64)
    values = np.take_along_axis(scores, order, axis=1).astype(np.float32)
    bad = (items < 0) | ~np.isfinite(values)
    items[bad], values[bad] = -1, -np.inf
    return items, values


def zscore_valid(scores, valid):
    s = np.where(valid, scores, np.nan)
    mean = np.nanmean(s, axis=1, keepdims=True)
    std = np.nanstd(s, axis=1, keepdims=True) + 1e-6
    return np.where(valid, (s - mean) / std, -np.inf)


def combine_rerank(items, rerank, first_stage, lam):
    """z(reranker) + lam * z(first stage) over each query's candidates."""
    valid = items >= 0
    return np.where(valid, zscore_valid(rerank, valid) + lam * zscore_valid(first_stage, valid), -np.inf)


def tune_lambda(items, rerank, first_stage, gold, grid=(0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5)):
    best = (-1.0, None)
    for lam in grid:
        score = recall_at_10(top_items(items, combine_rerank(items, rerank, first_stage, lam)), gold)
        if score > best[0] + 1e-9:
            best = (score, float(lam))
    return best[1], best[0]
