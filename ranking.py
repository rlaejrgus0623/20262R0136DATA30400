"""CPU-side ranking: lexical index, category model, candidate pools, score fusion, assignment.

Kept free of torch so it can be tested without a GPU. retrieval.py supplies the dense scores.
"""
import html
import re
try:
    import resource  # Unix only; used for the peak-RAM log line
except ImportError:
    resource = None
import time

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge, SGDClassifier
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
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024 if resource else float("nan")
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
                 rounds=3, log=print, tunable=None):
    """Coordinate ascent on Recall@10 over per-channel weights (only `tunable` ones if given)."""
    weights = dict(start)
    best = recall_at_10(top_items(pools, weighted_scores(pools, z, names, weights)), gold)
    for r in range(rounds):
        improved = False
        for name in (tunable or names):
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


# ----------------------------------------------------------------------------- review metadata
YEAR_MS = 365.25 * 86400 * 1000
STAT_NAMES = ("year_mean", "year_median", "log_helpful_votes", "rating", "verified_share")


def review_stats(review_lists):
    """Per review group: mean and median review year, mean log(1 + helpful votes), mean rating,
    share of verified purchases. Empty groups give NaN (ignored by the z-scores)."""
    out = np.full((len(review_lists), len(STAT_NAMES)), np.nan)
    for i, revs in enumerate(review_lists):
        if not revs:
            continue
        years = np.array([float(r.get("timestamp") or 0) for r in revs]) / YEAR_MS + 1970
        out[i] = (years.mean(), np.median(years),
                  np.mean(np.log1p([float(r.get("helpful_vote") or 0) for r in revs])),
                  np.mean([float(r.get("rating") or 0) for r in revs]),
                  np.mean([float(bool(r.get("verified_purchase"))) for r in revs]))
    return out


class EraModel:
    """When a product was on sale: product text -> mean year of its reviews (ridge regression on
    word TF-IDF), learned from labelled products. Labelled products get out-of-fold predictions
    so that they look like unseen products (as in CategoryModel). Channel score:
    -|predicted year of the product - mean review year of the query|."""

    def __init__(self, alpha=3.0, folds=5, max_features=300_000):
        self.alpha, self.folds, self.max_features = alpha, folds, max_features

    def fit(self, item_texts, items, years):
        items, years = np.asarray(items, dtype=np.int64), np.asarray(years, dtype=np.float64)
        try:
            X = TfidfVectorizer(min_df=3, ngram_range=(1, 2), max_features=self.max_features,
                                sublinear_tf=True, dtype=np.float32).fit_transform(item_texts)
        except ValueError:  # tiny test catalogs
            X = TfidfVectorizer(sublinear_tf=True, dtype=np.float32).fit_transform(item_texts)
        pred = Ridge(alpha=self.alpha).fit(X[items], years).predict(X)
        if len(items) >= 2 * self.folds:
            for a, b in KFold(self.folds, shuffle=True, random_state=SEED).split(items):
                pred[items[b]] = Ridge(alpha=self.alpha).fit(X[items[a]], years[a]).predict(X[items[b]])
        self.pred = pred
        return self

    def scores(self, query_years):
        return (-np.abs(self.pred[None, :] - np.asarray(query_years, dtype=np.float64)[:, None])).astype(np.float32)


class SeenMatch:
    """For products whose own reviews are known (training products): how well those reviews match
    the query's reviews in time, helpful votes, rating and verified share. A logistic regression on
    |differences| of review_stats, fitted on training queries: 3 of a query's reviews against its
    other 2 (same product) or against those of a random product of the same category."""

    def fit(self, review_lists, categories, split=3, seed=SEED):
        rng = np.random.default_rng(seed)
        q = review_stats([r[:split] for r in review_lists])
        k = review_stats([r[split:] for r in review_lists])
        by = {}
        for i, c in enumerate(categories):
            by.setdefault(c, []).append(i)
        pos, neg = [], []
        for i, c in enumerate(categories):
            peers = [j for j in by[c] if j != i]
            if peers:
                j = peers[rng.integers(len(peers))]
                pos.append(np.abs(q[i] - k[i]))
                neg.append(np.abs(q[i] - k[j]))
        X = np.nan_to_num(np.array(pos + neg))
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        model = LogisticRegression(max_iter=2000).fit(X, y)
        self.coef = model.coef_[0]
        self.pair_accuracy = float(model.score(X, y))
        return self

    def scores(self, query_stats, known_items, known_stats, n_products):
        out = np.full((len(query_stats), n_products), np.nan, dtype=np.float32)
        out[:, known_items] = np.abs(query_stats[:, None, :] - known_stats[None, :, :]) @ self.coef
        return out

    @staticmethod
    def component_scores(query_stats, known_items, known_stats, n_products, j):
        """-|difference| of one review statistic (index j of STAT_NAMES) against known reviews."""
        out = np.full((len(query_stats), n_products), np.nan, dtype=np.float32)
        out[:, known_items] = -np.abs(query_stats[:, None, j] - known_stats[None, :, j])
        return out


def query_context(review_lists):
    """Per query: spread of its review years (std, range), mean log(1 + helpful votes), mean
    rating, verified share. Tells the final stage how reliable review-statistic matching is."""
    out = np.zeros((len(review_lists), 5), dtype=np.float32)
    for i, revs in enumerate(review_lists):
        if not revs:
            continue
        years = np.array([float(r.get("timestamp") or 0) for r in revs]) / YEAR_MS + 1970
        out[i] = (years.std(), np.ptp(years),
                  np.mean(np.log1p([float(r.get("helpful_vote") or 0) for r in revs])),
                  np.mean([float(r.get("rating") or 0) for r in revs]),
                  np.mean([float(bool(r.get("verified_purchase"))) for r in revs]))
    return out


def union_candidates(items, extra):
    """Each row's candidates followed by the extra candidates it does not have yet (-1 padding)."""
    out = np.full((len(items), items.shape[1] + extra.shape[1]), -1, dtype=items.dtype)
    out[:, :items.shape[1]] = items
    for r in range(len(items)):
        new = extra[r][(extra[r] >= 0) & ~np.isin(extra[r], items[r])]
        out[r, items.shape[1]:items.shape[1] + len(new)] = new
    return out


def pool_values(pools, values, items):
    """values (n, P) aligned with the pools, read at candidate items (n, k); -inf for padding."""
    got = candidate_columns(pools, values[..., None].astype(np.float32), items)[..., 0]
    return np.where(items >= 0, got, -np.inf).astype(np.float32)


def append_channel(pools, z, score_fn, block=64):
    """Add a channel to existing pools: z-score score_fn(start, stop) (rows, n_products) over the
    catalog per query and keep the values of the pool items. Adds no candidates."""
    col = np.zeros(pools.shape, dtype=np.float16)
    for start in range(0, len(pools), block):
        stop = min(start + block, len(pools))
        zz = zscore_rows(score_fn(start, stop))
        p = pools[start:stop]
        col[start:stop] = np.where(p >= 0, np.take_along_axis(zz, np.maximum(p, 0), axis=1), 0.0)
    return np.concatenate([z, col[..., None]], axis=2)


def candidate_columns(pools, z, items):
    """Channel z-scores (n, k, C) of candidate items (n, k) taken from the pools (0 if absent)."""
    out = np.zeros(items.shape + (z.shape[2],), dtype=np.float32)
    for r in range(len(items)):
        n_valid = int((pools[r] >= 0).sum())
        row = pools[r, :n_valid]  # np.unique output: sorted, padding (-1) after it
        if n_valid == 0:
            continue
        pos = np.clip(np.searchsorted(row, items[r]), 0, n_valid - 1)
        ok = (items[r] >= 0) & (row[pos] == items[r])
        out[r, ok] = z[r, pos[ok]]
    return out


def stage_features(items, first_stage, pools, z, rerank_scores_list):
    """Final-stage features over each query's candidates, each z-scored over the candidates:
    [fused first-stage score, every pool channel..., every reranker...]. Padding -> 0."""
    valid = items >= 0
    cols = [first_stage] + list(np.moveaxis(candidate_columns(pools, z, items), 2, 0)) + list(rerank_scores_list)
    feats = np.stack([zscore_valid(c, valid) for c in cols], axis=2)
    return np.where(valid[..., None], feats, 0.0).astype(np.float32)


STAGE_BASE = ("fused", "bm25", "character", "pretrained", "finetuned", "category", "era", "era_knn",
              "meta_seen", "meta_dt", "meta_dh", "meta_dr", "meta_dv", "rerank", "rerank2")
META_COMPONENTS = {"meta_dt": 0, "meta_dh": 2, "meta_dr": 3, "meta_dv": 4}  # -> index in STAT_NAMES


def stage_matrix(F, feat_names, items, known_items, query_ctx=None):
    """Per-candidate features (n, k, d) for the learned final stage: the z-scored stage features
    (missing ones -> 0), whether the candidate is a training product, the reranker rank within the
    query, and query context: the best meta_seen among training-product candidates, the
    candidate's gap to it, whether any candidate is a training product, the reranker's top-1 margin."""
    n, k = items.shape
    valid = items >= 0
    zero = np.zeros((n, k), dtype=np.float32)
    get = lambda name: F[..., feat_names.index(name)] if name in feat_names else zero
    known = np.isin(items, known_items) & valid
    rr = np.where(valid, get("rerank"), -np.inf)
    rank = np.argsort(np.argsort(-rr, axis=1, kind="stable"), axis=1) / max(k - 1, 1)
    meta = np.where(known, get("meta_seen"), -np.inf)
    best = meta.max(axis=1, keepdims=True)
    best = np.where(np.isfinite(best), best, 0.0)
    gap = np.where(known, get("meta_seen") - best, -5.0)
    top2 = -np.sort(-rr, axis=1)[:, :2] if k >= 2 else np.zeros((n, 2))
    margin = np.where(np.isfinite(top2).all(axis=1, keepdims=True), top2[:, :1] - top2[:, 1:2], 0.0)
    cols = [get(name) for name in STAGE_BASE] + [
        known.astype(np.float32), rank, np.broadcast_to(best, (n, k)), gap,
        np.broadcast_to(known.any(axis=1, keepdims=True), (n, k)).astype(np.float32),
        np.broadcast_to(margin, (n, k))]
    ctx = np.zeros((n, 5), dtype=np.float32) if query_ctx is None else np.asarray(query_ctx, dtype=np.float32)
    cols += [np.broadcast_to(ctx[:, j:j + 1], (n, k)) for j in range(ctx.shape[1])]
    return np.stack(cols, axis=2).astype(np.float32)


class StageModel:
    """Learned final stage on stage_matrix features, each query part weighted by its share of test
    queries.
      kind="gbdt"        gradient-boosted trees trained pointwise (gold or not). bags=1 is the v7-v9
                         model exactly; bags>1 averages models fitted on 80% of the queries of every
                         part with 80% of the features per split (less variance, same bias).
      kind="lambdarank"  LightGBM LambdaMART: learns the order within each query directly instead
                         of P(gold) per candidate. Needs `pip install lightgbm` (ImportError otherwise)."""

    def __init__(self, seed=SEED, kind="gbdt", bags=1, subsample=0.8, params=None):
        if kind not in ("gbdt", "lambdarank"):
            raise ValueError(f"unknown final-stage model {kind}")
        self.seed, self.kind, self.bags, self.subsample = seed, kind, bags, subsample
        self.params = dict(params or {})  # overrides of the GBDT options below (variants *_reg / *_slow)

    def _rows(self, parts, rng=None):
        """Flatten the parts to candidate rows (queries stay contiguous, as LambdaMART needs).
        With `rng`, each part keeps a random `subsample` share of its queries."""
        Xs, ys, ws, groups = [], [], [], []
        for X, items, gold, share in parts:
            gold = np.asarray(gold)
            if rng is not None:
                keep = np.sort(rng.choice(len(items), size=max(1, int(round(self.subsample * len(items)))),
                                          replace=False))
                X, items, gold = X[keep], items[keep], gold[keep]
            valid = items >= 0
            if not valid.any():
                continue
            label = items == gold[:, None]
            if self.kind == "lambdarank":
                # a query without its gold among the candidates has no pair to learn from
                use = valid.any(axis=1) & (label & valid).any(axis=1)
                X, items, label, valid = X[use], items[use], label[use], valid[use]
                per_query = np.full((len(items), 1), share / max(len(use), 1))
                groups.append(valid.sum(axis=1))
            else:
                per_query = share / len(items) / np.maximum(valid.sum(axis=1, keepdims=True), 1)
            Xs.append(X[valid])
            ys.append(label[valid])
            ws.append(np.broadcast_to(per_query, items.shape)[valid])
        w = np.concatenate(ws)
        return (np.concatenate(Xs), np.concatenate(ys), w / w.mean(),
                np.concatenate(groups) if groups else None)

    def _fit_one(self, X, y, w, groups, seed, bagged):
        if self.kind == "lambdarank":
            import os
            import lightgbm as lgb
            model = lgb.LGBMRanker(
                objective="lambdarank", n_estimators=300, learning_rate=0.05, num_leaves=31,
                min_child_samples=50, reg_lambda=1.0, colsample_bytree=0.8 if bagged else 1.0,
                lambdarank_truncation_level=20, random_state=seed, deterministic=True,
                force_row_wise=True, n_jobs=int(os.environ.get("OMP_NUM_THREADS", 4)), verbose=-1)
            return model.fit(X, y.astype(np.int32), group=groups, sample_weight=w)
        from sklearn.ensemble import HistGradientBoostingClassifier
        options = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50,
                       l2_regularization=1.0, random_state=seed)
        if bagged:
            options["max_features"] = 0.8  # scikit-learn >= 1.4
        options.update(self.params)
        return HistGradientBoostingClassifier(**options).fit(X, y, sample_weight=w)

    def fit(self, parts):
        """parts: list of (X (n, k, d), items (n, k), gold (n,), share of test queries)."""
        self.models = []
        for b in range(self.bags):
            rng = np.random.default_rng(self.seed + 1000 + b) if self.bags > 1 else None
            X, y, w, groups = self._rows(parts, rng)
            self.models.append(self._fit_one(X, y, w, groups, self.seed + b, self.bags > 1))
        self.model = self.models[0]
        return self

    def _raw(self, model, X):
        return model.predict(X) if self.kind == "lambdarank" else model.decision_function(X)

    def scores(self, X, items):
        valid = items >= 0
        out = np.full(items.shape, -np.inf, dtype=np.float32)
        if valid.any():
            out[valid] = np.mean([self._raw(m, X[valid]) for m in self.models], axis=0)
        return out


# Final-stage variants compared on tune (5-fold CV): name[+x], "+x" adds stage_extra features.
STAGE_VARIANTS = {"gbdt": {"kind": "gbdt"}, "gbdt_bag": {"kind": "gbdt", "bags": 5},
                  "gbdt_bag15": {"kind": "gbdt", "bags": 15},
                  # stronger regularisation: the final stage learns from ~2,000 tune queries (run 017 over-fit)
                  "gbdt_bag_reg": {"kind": "gbdt", "bags": 5, "params": {
                      "max_leaf_nodes": 15, "min_samples_leaf": 200, "l2_regularization": 5.0, "max_features": 0.5}},
                  # slower learning, more trees, smaller trees
                  "gbdt_bag_slow": {"kind": "gbdt", "bags": 5, "params": {
                      "learning_rate": 0.025, "max_iter": 500, "max_leaf_nodes": 15, "min_samples_leaf": 100}},
                  "lgb_rank": {"kind": "lambdarank"}, "lgb_rank_bag": {"kind": "lambdarank", "bags": 5}}


def parse_stage_variant(name):
    """'gbdt_bag+x' -> ({'kind': 'gbdt', 'bags': 5}, True)."""
    base, plus, suffix = name.strip().partition("+")
    if base not in STAGE_VARIANTS or (plus and suffix != "x"):
        raise ValueError(f"unknown final-stage variant {name!r}: use one of {sorted(STAGE_VARIANTS)}, optionally +x")
    return dict(STAGE_VARIANTS[base]), bool(plus)


EXTRA_GAP = ("rerank", "rerank2", "fused", "finetuned", "bm25")
EXTRA_RANK = ("rerank2", "fused", "finetuned", "bm25")
EXTRA_NAMES = ([f"gap_{n}" for n in EXTRA_GAP] + [f"rank_{n}" for n in EXTRA_RANK] + ["agree_top10"])


def stage_extra(F, feat_names, items, top=10):
    """Extra final-stage features, all relative to the query's own candidates (so they do not depend
    on the scale of a model's scores, which differs between the tune/holdout reranker and the test
    reranker): the gap to the best candidate for the main scores, the rank under the main scores
    other than the reranker's (already in stage_matrix), and the share of those scores that put the
    candidate in their top 10. A score that is missing gives a column of zeros (fixed width)."""
    n, k = items.shape
    valid = items >= 0
    zero = np.zeros((n, k), dtype=np.float32)
    present = {name: F[..., feat_names.index(name)] for name in set(EXTRA_GAP) | set(EXTRA_RANK)
               if name in feat_names}
    ranks = {name: np.argsort(np.argsort(-np.where(valid, x, -np.inf), axis=1, kind="stable"), axis=1)
             for name, x in present.items()}
    cols = []
    for name in EXTRA_GAP:
        if name not in present:
            cols.append(zero)
            continue
        x = np.where(valid, present[name], -np.inf)
        best = x.max(axis=1, keepdims=True)
        cols.append(np.where(valid & np.isfinite(best), present[name] - np.where(np.isfinite(best), best, 0), -10.0))
    for name in EXTRA_RANK:
        cols.append(ranks[name] / max(k - 1, 1) if name in ranks else zero)
    agree = sum((r < top).astype(np.float32) for r in ranks.values()) / max(len(ranks), 1)
    cols.append(np.where(valid, agree, 0.0))
    return np.stack(cols, axis=2).astype(np.float32)


TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
COLORS = frozenset("""black white red blue green yellow orange purple pink brown gray grey silver gold beige
ivory navy teal turquoise maroon burgundy tan khaki olive cream charcoal bronze copper rose clear""".split())
TEXT_NAMES = ("title_overlap", "text_overlap", "store_match", "number_match", "color_match", "color_conflict",
              "gap_title_overlap", "gap_text_overlap", "rank_title_overlap")


class TextMatcher:
    """Fine-grained evidence that separates look-alike products of the same category (most v10 errors):
    IDF-weighted overlap of review words with the candidate's title and whole text, brand (store) named in
    the reviews, numbers (sizes, counts, model numbers) and colours mentioned in the reviews and present
    in (or contradicted by) the product text, plus each overlap's gap to the best candidate and its rank.
    Computed for candidates only, on the data machine; the features are numbers."""

    def __init__(self, fields, max_text_tokens=400):
        self.title, self.text, self.store = [], [], []
        df = {}
        for title, store, features, description in fields:
            t = set(TOKEN_RE.findall(title.lower()))
            x = set(TOKEN_RE.findall(" ".join((title, store, features, description)).lower())[:max_text_tokens])
            self.title.append(t)
            self.text.append(x)
            self.store.append({w for w in TOKEN_RE.findall(store.lower()) if len(w) >= 3})
            for w in x:
                df[w] = df.get(w, 0) + 1
        n = len(fields)
        self.idf = {w: float(np.log((n + 1) / (c + 0.5))) for w, c in df.items()}

    def features(self, groups, items):
        n, k = items.shape
        out = np.zeros((n, k, len(TEXT_NAMES)), dtype=np.float32)
        for r in range(n):
            words = set(TOKEN_RE.findall(" ".join(groups[r]).lower()))
            w_idf = {w: self.idf.get(w, 0.0) for w in words}
            mass = sum(w_idf.values()) or 1.0
            nums = {w for w in words if w[0].isdigit()}
            cols = words & COLORS
            for c in range(k):
                i = items[r, c]
                if i < 0:
                    continue
                title, text = self.title[i], self.text[i]
                p_cols = text & COLORS
                out[r, c, 0] = sum(w_idf[w] for w in words & title) / mass
                out[r, c, 1] = sum(w_idf[w] for w in words & text) / mass
                out[r, c, 2] = float(bool(self.store[i] & words))
                out[r, c, 3] = len(nums & text) / len(nums) if nums else 0.0
                out[r, c, 4] = len(cols & p_cols) / len(cols) if cols else 0.0
                out[r, c, 5] = len(p_cols - cols) / len(p_cols) if (cols and p_cols) else 0.0
        valid = items >= 0
        for j, src in ((6, 0), (7, 1)):
            x = np.where(valid, out[..., src], -np.inf)
            out[..., j] = np.where(valid, out[..., src] - x.max(axis=1, keepdims=True), 0.0)
        x = np.where(valid, out[..., 0], -np.inf)
        out[..., 8] = np.argsort(np.argsort(-x, axis=1, kind="stable"), axis=1) / max(k - 1, 1)
        return np.where(valid[..., None], out, 0.0).astype(np.float32)


SEENREV_NAMES = ("seenrev_max", "seenrev_mean", "seenrev_frac", "gap_seenrev_max")


class SeenReviewMatcher:
    """Rare-word evidence from the training reviews of a candidate that is a training product: for each
    query review, the IDF-weighted share of its rare words (in at most `max_df_share` of the fit reviews)
    that also occur in one of the candidate's reference reviews; then the best review, the mean over the
    query's reviews and the share of query reviews with any such word, plus the best value's gap to the
    query's best candidate. Every product gets exactly its last `refs` reviews as references (the proxy's
    known gold has 2), so the number of references cannot reveal the proxy gold; shares, not counts,
    so 3-review proxy queries and 5-review queries look alike. Candidates without references get 0."""

    def __init__(self, fit_review_lists, refs=2, max_df_share=0.01, query_reviews=0, drop_frac=False):
        df, n = {}, 0
        for revs in fit_review_lists:
            for text in revs:
                n += 1
                for w in set(TOKEN_RE.findall(text.lower())):
                    df[w] = df.get(w, 0) + 1
        cut = max_df_share * n
        self.idf = {w: float(np.log((n + 1) / (c + 0.5))) for w, c in df.items() if c <= cut}
        self.common = {w for w, c in df.items() if c > cut}
        self.unseen_idf = float(np.log((n + 1) / 0.5))
        self.refs = refs
        # query_reviews > 0: use only the first `query_reviews` reviews of every query, so 5-review
        # queries (real, test) and 3-review proxy queries give features from the same number of reviews
        self.query_reviews = query_reviews
        # drop_frac: leave out the share of query reviews with any match (its values are multiples of
        # 1/number of reviews, so it can reveal the review count)
        self.cols = [0, 1, 3] if drop_frac else [0, 1, 2, 3]

    def rare(self, text):
        return {w: self.idf.get(w, self.unseen_idf) for w in set(TOKEN_RE.findall(text.lower()))
                if w not in self.common and len(w) >= 3}

    def references(self, items, raw_review_lists):
        """item index -> list of rare-word sets of its last `refs` reviews."""
        return {int(i): [set(self.rare(clean(r["text"]))) for r in revs[-self.refs:]]
                for i, revs in zip(items, raw_review_lists)}

    def features(self, groups, items, ref):
        n, k = items.shape
        out = np.zeros((n, k, len(SEENREV_NAMES)), dtype=np.float32)
        for r in range(n):
            g = groups[r][:self.query_reviews] if self.query_reviews > 0 else groups[r]
            q = [w for w in (self.rare(t) for t in g) if w]
            if not q:
                continue
            for c in range(k):
                refs_c = ref.get(int(items[r, c])) if items[r, c] >= 0 else None
                if not refs_c:
                    continue
                best = [max((sum(w[t] for t in w.keys() & rs) for rs in refs_c), default=0.0) / sum(w.values())
                        for w in q]
                out[r, c, 0] = max(best)
                out[r, c, 1] = sum(best) / len(best)
                out[r, c, 2] = sum(b > 0 for b in best) / len(best)
        valid = items >= 0
        x = np.where(valid, out[..., 0], -np.inf)
        out[..., 3] = np.where(valid, out[..., 0] - x.max(axis=1, keepdims=True), 0.0)
        return np.where(valid[..., None], out, 0.0).astype(np.float32)[..., self.cols]


def review_subsets(groups, size=3, count=10):
    """`count` reorderings of every query's reviews whose first `size` reviews run through the
    size-subsets of that query's reviews (10 = C(5, 3); a query with fewer distinct reviews cycles
    through its own subsets). With SeenReviewMatcher(query_reviews=size), variant j sees subset j."""
    from itertools import combinations
    out = [[] for _ in range(count)]
    for g in groups:
        subs = list(combinations(range(len(g)), min(size, len(g)))) or [()]
        for j in range(count):
            first = subs[j % len(subs)]
            out[j].append([g[i] for i in first] + [g[i] for i in range(len(g)) if i not in first])
    return out


def ensemble_scores(model, part, rows=None):
    """Final-stage scores of a part; with part["alt"] (variants of the columns part["alt_cols"]),
    the mean raw score over the variants (score averaging, not feature averaging)."""
    sel = (lambda a: a) if rows is None else (lambda a: a[rows])
    X, items = sel(part["X"]), sel(part["items"])
    if not part.get("alt"):
        return model.scores(X, items)
    X = X.copy()
    total = None
    for a in part["alt"]:
        X[..., part["alt_cols"]] = sel(a)
        s = model.scores(X, items)
        total = s if total is None else total + s
    return total / len(part["alt"])


TEXT2_NAMES = ("rev_max_title", "rev_mean_title", "rev_max_text", "bigram_text", "features_overlap",
               "description_overlap", "model_token_match", "gap_rev_max_title", "gap_bigram_text")


class TextMatcher2(TextMatcher):
    """Deeper lexical evidence (run 012 showed exact-word evidence helps): the best single review's IDF
    overlap with the title/text (one precise review can identify a product even if the others are vague),
    word-bigram overlap with the product text (phrases), overlap with the features and description fields
    separately, and alphanumeric model-like tokens (e.g. x200) shared by reviews and product."""

    def __init__(self, fields, max_text_tokens=400):
        super().__init__(fields, max_text_tokens)
        self.feat, self.desc, self.bigrams = [], [], []
        for title, store, features, description in fields:
            self.feat.append(set(TOKEN_RE.findall(features.lower())[:max_text_tokens]))
            self.desc.append(set(TOKEN_RE.findall(description.lower())[:max_text_tokens]))
            toks = TOKEN_RE.findall(" ".join((title, features, description)).lower())[:max_text_tokens]
            self.bigrams.append(set(zip(toks, toks[1:])))

    def features(self, groups, items):
        n, k = items.shape
        out = np.zeros((n, k, len(TEXT2_NAMES)), dtype=np.float32)
        for r in range(n):
            revs = []
            for text in groups[r]:
                words = set(TOKEN_RE.findall(text.lower()))
                if words:
                    w = {t: self.idf.get(t, 0.0) for t in words}
                    revs.append((words, w, sum(w.values()) or 1.0))
            all_words = set().union(*(x[0] for x in revs)) if revs else set()
            w_all = {t: self.idf.get(t, 0.0) for t in all_words}
            toks = TOKEN_RE.findall(" ".join(groups[r]).lower())
            q_bigrams = set(zip(toks, toks[1:]))
            models = {t for t in all_words if any(ch.isdigit() for ch in t) and any(ch.isalpha() for ch in t)}
            mass_all = sum(w_all.values()) or 1.0
            for c in range(k):
                i = items[r, c]
                if i < 0:
                    continue
                title, text = self.title[i], self.text[i]
                if revs:
                    per_t = [sum(w[t] for t in words & title) / m for words, w, m in revs]
                    per_x = [sum(w[t] for t in words & text) / m for words, w, m in revs]
                    out[r, c, 0], out[r, c, 1], out[r, c, 2] = max(per_t), float(np.mean(per_t)), max(per_x)
                out[r, c, 3] = len(q_bigrams & self.bigrams[i]) / len(q_bigrams) if q_bigrams else 0.0
                out[r, c, 4] = sum(w_all[t] for t in all_words & self.feat[i]) / mass_all
                out[r, c, 5] = sum(w_all[t] for t in all_words & self.desc[i]) / mass_all
                out[r, c, 6] = len(models & text) / len(models) if models else 0.0
        valid = items >= 0
        for j, src in ((7, 0), (8, 3)):
            x = np.where(valid, out[..., src], -np.inf)
            out[..., j] = np.where(valid, out[..., src] - x.max(axis=1, keepdims=True), 0.0)
        return np.where(valid[..., None], out, 0.0).astype(np.float32)


SECOND_PASS_NAMES = ("r2_z", "r2_rank", "r2_gap", "r2_scored")


def top_by_score(items, scores, k):
    """The k candidates with the highest scores per row (padding -1)."""
    order = np.argsort(-np.where(items >= 0, scores, -np.inf), axis=1, kind="stable")[:, :k]
    top = np.take_along_axis(items, order, axis=1)
    top[np.take_along_axis(scores, order, axis=1) == -np.inf] = -1
    return top


def second_pass_features(scores):
    """Features from a second-pass reranker that scored only some candidates (others -inf): z-score and
    rank among the scored candidates, gap to the best, and whether the candidate was scored."""
    scored = np.isfinite(scores)
    s = np.where(scored, scores, np.nan)
    mean = np.nanmean(np.where(scored.any(axis=1, keepdims=True), s, 0.0), axis=1, keepdims=True)
    std = np.nanstd(np.where(scored.any(axis=1, keepdims=True), s, 0.0), axis=1, keepdims=True) + 1e-6
    z = np.where(scored, (s - mean) / std, -3.0)
    best = np.nanmax(np.where(scored.any(axis=1, keepdims=True), s, 0.0), axis=1, keepdims=True)
    gap = np.where(scored, s - best, -10.0)
    n_scored = np.maximum(scored.sum(axis=1, keepdims=True), 1)
    rank = np.argsort(np.argsort(-np.where(scored, scores, -np.inf), axis=1, kind="stable"), axis=1)
    rank = np.where(scored, rank / np.maximum(n_scored - 1, 1), 1.5)
    return np.stack([z, rank, gap, scored.astype(np.float32)], axis=2).astype(np.float32)


def lookup_scores(items_src, scores_src, items_dst, missing="error"):
    """Scores (n, k_dst) of items_dst read from scores_src aligned with items_src; every valid
    destination item must be among that row's source items (missing="error") or gets -inf
    (missing="-inf"). Padding (-1) -> -inf."""
    out = np.full(items_dst.shape, -np.inf, dtype=np.float32)
    for r in range(len(items_dst)):
        src = items_src[r]
        ok = src >= 0
        order = np.argsort(src[ok], kind="stable")
        keys, vals = src[ok][order], scores_src[r][ok][order]
        dst = items_dst[r]
        need = dst >= 0
        pos = np.clip(np.searchsorted(keys, dst[need]), 0, max(len(keys) - 1, 0))
        found = (keys[pos] == dst[need]) if len(keys) else np.zeros(int(need.sum()), dtype=bool)
        if missing == "error" and not found.all():
            raise KeyError(f"row {r}: destination candidates missing from the source candidates")
        cols = np.nonzero(need)[0]
        out[r, cols[found]] = vals[pos[found]] if len(keys) else out[r, cols[found]]
    return out


def hit_mask(items, scores, gold, k=10):
    """Per query: is the gold product in the top k under `scores`?"""
    return (top_items(items, scores, k) == np.asarray(gold)[:, None]).any(axis=1)


def evaluate_stage(parts, cfg, fold, share, log=None, keep_models=False):
    """One final-stage configuration: 5-fold CV on the tune parts (out-of-fold top 10 per query)
    and a model fitted on all tune parts judged on the holdout parts.
    parts: {(kind, split): {"items", "gold", "X"}}, kind in real/seen/unseen, split in tune/holdout;
    the tune parts share their queries (row r = tune query r), so `fold` applies to all of them.
    share(kind) -> share of test queries. Returns recalls and per-query hits."""
    def fit(labels, rows=None):
        sel = (lambda a: a) if rows is None else (lambda a: a[rows])
        return StageModel(**cfg).fit([(sel(p["X"]), sel(p["items"]), sel(p["gold"]), share(a) / len(labels))
                                      for (a, b), p in parts.items() if b in labels])

    oof = {key: np.full(p["items"].shape, -np.inf, dtype=np.float32) for key, p in parts.items() if key[1] == "tune"}
    fold_models = []
    for f in np.unique(fold):
        m = fit({"tune"}, fold != f)
        if keep_models:
            fold_models.append(m)
        for key in oof:
            p = parts[key]
            oof[key][fold == f] = ensemble_scores(m, p, fold == f)
    cv_hits = {key[0]: hit_mask(parts[key]["items"], o, parts[key]["gold"]) for key, o in oof.items()}
    m = fit({"tune"})
    hold_top, hold_rank, hold_scores = {}, {}, {}
    for (a, b), p in parts.items():
        if b == "holdout":
            s = ensemble_scores(m, p)
            hold_scores[a] = s
            hold_top[a] = top_items(p["items"], s)
            hold_rank[a] = gold_ranks(p["items"], s, np.asarray(p["gold"]))  # 1-based, inf = not a candidate
    hold_hits = {a: (t == np.asarray(parts[(a, "holdout")]["gold"])[:, None]).any(axis=1) for a, t in hold_top.items()}
    out = {"cv": {a: float(h.mean()) for a, h in cv_hits.items()},
           "holdout": {a: float(h.mean()) for a, h in hold_hits.items()},
           "cv_hits": cv_hits, "holdout_hits": hold_hits, "holdout_top": hold_top, "holdout_rank": hold_rank,
           "holdout_scores": hold_scores}
    if keep_models:  # for post-processing studies: validation models and every candidate's raw score
        out["models"] = {"folds": fold_models, "tune": m}
        out["val"] = {f"{a}_{b}": {"items": p["items"], "gold": np.asarray(p["gold"]),
                                   "scores": oof[(a, b)] if b == "tune" else hold_scores[a]}
                      for (a, b), p in parts.items()}
    return out


def paired(hits, base_hits):
    """Queries won / lost against a baseline on the same queries, and a two-sided sign-test p-value."""
    import math
    wins, losses = int((hits & ~base_hits).sum()), int((~hits & base_hits).sum())
    n, low = wins + losses, min(wins, losses)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(low + 1)) / 2 ** n)
    return wins, losses, p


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


def _row_z(pools, scores):
    valid = (pools >= 0) & np.isfinite(scores)
    s = np.where(valid, scores, np.nan).astype(np.float64)
    z = (s - np.nanmean(s, axis=1, keepdims=True)) / (np.nanstd(s, axis=1, keepdims=True) + 1e-6)
    return valid, z


def competition_penalty(pools, scores, tau=1.0, lam=1.0, return_penalty=False):
    """Confidence-aware competition: S(q,i) = z_qi - lam * C_qi with p_qi = softmax_i(z_qi / tau) and
    C_qi = max over the OTHER queries r of p_ri (0 when no other query has product i as a candidate).
    Uses each product's largest and second-largest p, so a query never competes with itself."""
    valid, z = _row_z(pools, scores)
    e = np.where(valid, z / tau, -np.inf)
    e = e - e.max(axis=1, keepdims=True)
    p = np.exp(e)
    p /= p.sum(axis=1, keepdims=True)
    rows, cols = np.nonzero(valid)
    items, pv = pools[rows, cols], p[rows, cols]
    order = np.lexsort((-pv, items))
    it_s, pv_s, rw_s = items[order], pv[order], rows[order]
    first = np.r_[True, it_s[1:] != it_s[:-1]]
    starts = np.flatnonzero(first)
    group = np.cumsum(first) - 1
    top1, top1_row = pv_s[starts], rw_s[starts]
    has2 = np.r_[starts[1:], len(it_s)] - starts > 1
    top2 = np.where(has2, pv_s[np.minimum(starts + 1, len(it_s) - 1)], 0.0)
    c_s = np.where(rw_s == top1_row[group], top2[group], top1[group])
    c = np.empty_like(c_s)
    c[order] = c_s
    pen = np.zeros(pools.shape)
    pen[rows, cols] = lam * c
    out = np.where(valid, z - pen, -np.inf)
    return (out, pen) if return_penalty else out


def postprocess(pools, scores, n_products, method="none", tau=1.0, weight=0.0):
    """Final-stage post-processing across all queries scored together: "dsm" = soft dual softmax
    (weight = alpha), "comp" = confidence-aware competition (weight = lambda), "none" = unchanged."""
    if method == "none":
        return scores
    if method == "dsm":
        return dual_softmax(pools, scores, n_products, tau=tau, alpha=weight)
    if method == "comp":
        return competition_penalty(pools, scores, tau=tau, lam=weight)
    raise ValueError(f"unknown post-processing {method}")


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


def extra_candidates(pools, seen_scores, base_items, known_items, m_top, m_known):
    """Training-product candidates added to the fused top-k candidates (base_items): the top m_top
    under `seen_scores` (the fused ranking with the training-product channels, as in v8-v10), then
    the best m_known training products (known_items) under the same scores that are neither base
    candidates nor among those, so that every one of them is new. (n, m_top + m_known) with -1
    padding; the first m_top columns are always the v8-v10 extras. None if both counts are 0."""
    parts = []
    if m_top > 0:
        parts.append(top_candidates(pools, seen_scores, m_top)[0])
    if m_known > 0:
        taken = np.concatenate([base_items] + parts, axis=1)
        ok = np.isin(pools, known_items) & (pools >= 0)
        for r in range(len(pools)):
            ok[r] &= ~np.isin(pools[r], taken[r])
        parts.append(top_candidates(pools, np.where(ok, seen_scores, -np.inf), m_known)[0])
    return np.concatenate(parts, axis=1) if parts else None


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
