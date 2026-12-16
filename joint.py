"""Post-stage adjustments on the final GBDT scores (CPU only, no retraining of earlier stages).

1. Review-metadata memory. For a candidate whose own reviews are known (a training product), compare
   the query's reviews with them on date, log(1 + helpful votes), rating and verified purchase:
   mean / median / mean pairwise / min pairwise distances, a Gaussian-kernel log-likelihood, and a
   smoothed Bernoulli likelihood for the verified flag. A gradient-boosted classifier, trained on
   proxy queries only (3 query reviews vs 2 known reviews for the gold AND for every competitor), turns
   them into a log-odds m; the score becomes z + a * (m - b) for candidates with known reviews,
   b = quantile q of m over those candidates. It never sees the 5-review real queries, so it cannot
   learn their review count (the run 031 failure); 5-review queries and 5-review memories are scored as
   the mean over paired 3-review / 2-review subsets, the same shape it was trained on.
2. Cross-query competition (all queries scored together): soft dual softmax, confidence-aware
   competition (ranking.postprocess) or sum-product belief propagation on the sparse query-product
   graph of each query's top K candidates (bp_scores).

`python joint.py apply --dump final_scores.npz --data data --config cfg.json --out file.csv` writes the
test submission of a fixed configuration (used by reproduce.sh)."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from ranking import _row_z, postprocess, top_items

SEED = 42
DAY_MS = 86_400_000.0
MEM_TOP = 50            # memory adjustment only for each query's top 50 by the final-stage score
N_SUBSETS = 10
KDE_BW = (30.0, 0.5, 0.75)   # days, log helpful votes, rating
MEMORY_NAMES = tuple(f"{f}_{s}" for f in ("days", "helpful", "rating")
                     for s in ("mean", "median", "pair_mean", "pair_min", "kde")) + ("verified_ll", "verified_gap")


# ----------------------------------------------------------------------------- review metadata
def review_meta(revs):
    """(n_reviews, 4): day number, log(1 + helpful votes), rating, verified flag."""
    return np.array([[float(r.get("timestamp") or 0) / DAY_MS, np.log1p(float(r.get("helpful_vote") or 0)),
                      float(r.get("rating") or 0), float(bool(r.get("verified_purchase")))] for r in revs],
                    dtype=np.float64).reshape(-1, 4)


def memory_features(Q, M):
    """Q (P, nq, 4) query reviews, M (P, nm, 4) known reviews of the candidate -> (P, len(MEMORY_NAMES))."""
    out = []
    for f, bw in enumerate(KDE_BW):
        q, m = Q[..., f], M[..., f]
        d = np.abs(q[:, :, None] - m[:, None, :])
        cols = [np.abs(q.mean(1) - m.mean(1)), np.abs(np.median(q, 1) - np.median(m, 1)), d.mean((1, 2)), d.min((1, 2))]
        if f == 0:  # day gaps are heavy-tailed
            cols = [np.log1p(c) for c in cols]
        kde = np.log(np.exp(-0.5 * (d / bw) ** 2).mean(2) + 1e-4).mean(1)
        out += cols + [kde]
    qv, mv = Q[..., 3], M[..., 3]
    p = (mv.sum(1) + 1.0) / (mv.shape[1] + 2.0)
    out.append((qv * np.log(p)[:, None] + (1 - qv) * np.log(1 - p)[:, None]).mean(1))
    out.append(np.abs(qv.mean(1) - mv.mean(1)))
    return np.stack(out, axis=1)


class Memory:
    """Known reviews of products: padded (n, 5, 4) metadata (rows repeated when fewer exist), counts,
    and a product -> row lookup."""

    def __init__(self, by_product, n_products, width=5):
        keys = sorted(by_product)
        self.pos = np.full(n_products, -1, dtype=np.int64)
        self.pos[keys] = np.arange(len(keys))
        self.arr, self.n = pad_meta([by_product[k] for k in keys], width)


def pad_meta(meta_list, width=5):
    arr = np.zeros((len(meta_list), width, 4))
    n = np.zeros(len(meta_list), dtype=np.int64)
    for j, m in enumerate(meta_list):
        n[j] = len(m)
        if len(m):
            arr[j] = m[np.arange(width) % len(m)]
    return arr, n


_COMBOS = {}


def _combos(n, k):
    key = (max(n, k), k)
    if key not in _COMBOS:
        _COMBOS[key] = np.array(list(itertools.combinations(range(key[0]), k)))
    return _COMBOS[key]


def pair_blocks(Qa, Qn, mem, pr, pm, one_memory, seed=SEED, rounds=None):
    """Feature blocks of (query row pr, memory row pm) pairs: round j pairs the j-th 3-review subset
    of the query with the j-th 2-review subset of the memory (random start per pair); one_memory keeps
    one random memory subset. Yields (pair indices, features)."""
    rng = np.random.default_rng(seed)
    offq = rng.integers(0, 1 << 30, len(pr))
    offm = rng.integers(0, 1 << 30, len(pr))
    keys = np.stack([Qn[pr], mem.n[pm]], axis=1)
    for cq, cm in np.unique(keys, axis=0):
        sel = np.flatnonzero((keys[:, 0] == cq) & (keys[:, 1] == cm))
        CQ, CM = _combos(int(cq), 3), _combos(int(cm), 2)
        R = min(max(len(CQ), 1 if one_memory else len(CM)), N_SUBSETS)
        if rounds is not None:
            R = min(R, rounds)
        for j in range(R):
            qi = CQ[(j + offq[sel]) % len(CQ)]
            mi = CM[(offm[sel] + (0 if one_memory else j)) % len(CM)]
            yield sel, memory_features(Qa[pr[sel][:, None], qi], mem.arr[pm[sel][:, None], mi]).astype(np.float32)


def pair_logodds(models, Qa, Qn, mem, pr, pm, one_memory, seed=SEED):
    """Mean log-odds over each pair's subset rounds, for every model in `models` (list)."""
    tot = np.zeros((len(models), len(pr)))
    cnt = np.zeros(len(pr))
    for sel, X in pair_blocks(Qa, Qn, mem, pr, pm, one_memory, seed):
        for k, model in enumerate(models):
            p = np.clip(model.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
            tot[k, sel] += np.log(p / (1 - p))
        cnt[sel] += 1
    return tot / np.maximum(cnt, 1)


def memory_entries(items, scores, mem):
    """Rows, columns and memory rows of every top-MEM_TOP candidate with known reviews."""
    sc = np.where(np.isfinite(scores) & (items >= 0), scores, -np.inf)
    cols = np.argsort(-sc, axis=1, kind="stable")[:, :MEM_TOP]
    it = np.take_along_axis(items, cols, axis=1)
    ok = (it >= 0) & np.isfinite(np.take_along_axis(sc, cols, axis=1))
    pos = np.where(ok, mem.pos[np.maximum(it, 0)], -1)
    r, k = np.nonzero(pos >= 0)
    return r, cols[r, k], pos[r, k], it[r, k]


def training_pairs(Qa, Qn, mem, items, scores, gold, rows, seed=SEED):
    """Proxy queries: gold (its 2 known reviews) vs every competitor with known reviews among the top
    MEM_TOP candidates, one random 2-review subset each: equal evidence on both sides."""
    rows = np.asarray(list(rows))
    r, c, pm, it = memory_entries(items[rows], scores[rows], mem)
    has_gold = np.isin(np.arange(len(rows)), r[it == gold[rows][r]])
    keep = has_gold[r]
    r, pm, it = r[keep], pm[keep], it[keep]
    y = (it == gold[rows][r]).astype(int)
    X = np.zeros((len(r), len(MEMORY_NAMES)), np.float32)
    for sel, Xb in pair_blocks(Qa, Qn, mem, rows[r], pm, one_memory=True, seed=seed, rounds=1):
        X[sel] = Xb
    return X, y, rows[r]


def fit_memory(X, y, kind="hgb", cols=None):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    Xs = X if cols is None else X[:, cols]
    if kind == "hgb":
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=SEED).fit(Xs, y)
    else:
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xs, y)
    return Cols(m, cols)


class Cols:
    def __init__(self, model, cols):
        self.model, self.cols = model, cols

    def predict_proba(self, X):
        return self.model.predict_proba(X if self.cols is None else X[:, self.cols])


def memory_adjust(items, scores, entries, m, a, b):
    """Row z-scores, plus a * (m - b) at the given (rows, cols) entries."""
    valid, z = _row_z(items, scores)
    out = np.where(valid, z, -np.inf)
    if a and len(m):
        out[entries[0], entries[1]] += a * (m - b)
    return out


# ----------------------------------------------------------------------------- belief propagation
def bp_scores(pools, scores, K=50, T=1.0, iters=(32,), damping=0.5, eps=0.0, null=None, betas=(1.0,)):
    """Sum-product BP for 'each query picks one of its top K candidates (or null), each product is
    rarely the answer of two queries' (pair penalty 1 - eps). Messages in log space with damping.
    Returns {(iteration, beta): scores}: u + beta * mu inside each query's top K (u = z / T, mu = log
    message from the products), the original order below them. beta = 0 keeps the original ranking."""
    valid, z = _row_z(pools, scores)
    zz = np.where(valid, z, -np.inf)
    order = np.argsort(-zz, axis=1, kind="stable")[:, :K]
    it = np.take_along_axis(pools, order, axis=1)
    u = np.take_along_axis(zz, order, axis=1) / T
    ok = np.isfinite(u) & (it >= 0)
    flat = np.where(ok, it, -1).ravel()
    e_idx = np.flatnonzero(flat >= 0)
    srt = np.argsort(flat[e_idx], kind="stable")
    e_s, p_s = e_idx[srt], flat[e_idx][srt]
    starts = np.flatnonzero(np.r_[True, p_s[1:] != p_s[:-1]])
    counts = np.diff(np.r_[starts, len(p_s)])
    log_keep = np.log1p(-eps) if eps < 1 else -np.inf
    mu = np.zeros(u.shape)
    snaps = {}
    for t in range(1, max(iters) + 1):
        a = np.where(ok, u + mu, -np.inf)
        peak = a.max(axis=1, keepdims=True)
        peak = np.where(np.isfinite(peak), peak, 0.0)
        L = peak[:, 0] + np.log(np.exp(a - peak).sum(axis=1))
        if null is not None:
            L = np.logaddexp(L, null)
        with np.errstate(divide="ignore", invalid="ignore"):
            excl = L[:, None] + np.log(np.maximum(-np.expm1(a - L[:, None]), 1e-30))
        nu = np.minimum(np.where(ok, u - excl, -np.inf), 50.0).ravel()[e_s]
        mx = np.maximum.reduceat(nu, starts)
        mx_e = np.repeat(mx, counts)
        ex = np.exp(nu - mx_e)
        tot = np.repeat(np.add.reduceat(ex, starts), counts)
        others = np.maximum(tot - ex, 0.0)
        with np.errstate(divide="ignore"):
            x = np.where(others > 0, log_keep + mx_e + np.log(np.maximum(others, 1e-300)), -np.inf)
        new = np.zeros(u.size)
        new[e_s] = -np.logaddexp(0.0, x)
        mu = damping * mu + (1 - damping) * new.reshape(u.shape)
        if t in iters:
            snaps[t] = mu.copy()
    out = {}
    for t, m in snaps.items():
        for beta in betas:
            S = np.where(valid, z - 1e6, -np.inf)
            np.put_along_axis(S, order, np.where(ok, u + beta * m, np.take_along_axis(S, order, axis=1)), axis=1)
            out[(t, beta)] = S
    return out


def post_scores(items, scores, n_products, cfg):
    """One cross-query configuration: {"method": none|dsm|comp|bp, ...}."""
    m = cfg.get("method", "none")
    if m in ("none", "dsm", "comp"):
        return postprocess(items, scores, n_products, m, cfg.get("tau", 1.0), cfg.get("weight", 0.0))
    res = bp_scores(items, scores, K=cfg["K"], T=cfg["T"], iters=(cfg["iters"],), damping=cfg["damping"],
                    eps=cfg["eps"], null=cfg.get("null"), betas=(cfg["beta"],))
    return res[(cfg["iters"], cfg["beta"])]


# ----------------------------------------------------------------------------- data
def load(dump_path, data_dir):
    """Saved final-stage scores + review metadata of every query and every training product."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent / "autoresearch"))
    import bench

    d = dict(np.load(dump_path))
    item_ids = d["item_ids"]
    index = {x: k for k, x in enumerate(item_ids)}
    data_dir = Path(data_dir)
    train = json.loads((data_dir / "train_gold.json").read_text(encoding="utf-8"))
    test = json.loads((data_dir / "test_queries.json").read_text(encoding="utf-8"))
    fit, tune, hold = bench.splits(train)
    if [r["query_id"] for r in test] != list(d["test_qids"]):
        raise ValueError("test queries differ from the dump")
    meta = {"fit": [review_meta(r["reviews"]) for r in fit], "tune": [review_meta(r["reviews"]) for r in tune],
            "holdout": [review_meta(r["reviews"]) for r in hold], "test": [review_meta(r["reviews"]) for r in test]}
    gold = {s: np.array([index[r["item_id"]] for r in rows]) for s, rows in (("fit", fit), ("tune", tune), ("holdout", hold))}
    for s in ("tune", "holdout"):
        if not np.array_equal(gold[s], d[f"val_real_{s}_gold"]):
            raise ValueError(f"{s} gold differs from the dump")
    return d, meta, gold, index


def known_memory(meta, gold, splits):
    """{product index: review metadata} for the golds of the given training splits (all reviews)."""
    mem = {}
    for sp in splits:
        for g, m in zip(gold[sp], meta[sp]):
            mem[int(g)] = m
    return mem


def part_memory(meta, gold, split, kind, fit_mem):
    """Known reviews for a validation part: fit golds (all 5 reviews), plus for seen proxies the split's
    golds with their reviews 3-4 (the same convention as the memory model's training pairs)."""
    if kind != "seen":
        return fit_mem
    mem = dict(fit_mem)
    for g, m in zip(gold[split], meta[split]):
        mem[int(g)] = m[3:]
    return mem


def part_queries(meta, split, kind):
    """Query review metadata of a validation part (proxies: reviews 0-2)."""
    return pad_meta([m if kind == "real" else m[:3] for m in meta[split]])


def train_final_memory(d, meta, gold, kind="hgb", splits=("tune", "holdout")):
    """Memory model on the seen proxies of the given validation splits (fixed seed)."""
    n_products = int(d["n_products"])
    fit_mem = known_memory(meta, gold, ["fit"])
    Xs, ys = [], []
    for sp in splits:
        Qa, Qn = part_queries(meta, sp, "seen")
        mem = Memory(part_memory(meta, gold, sp, "seen", fit_mem), n_products)
        X, y, _ = training_pairs(Qa, Qn, mem, d[f"val_seen_{sp}_items"], d[f"val_seen_{sp}_scores"], gold[sp],
                                 range(len(Qn)))
        Xs.append(X)
        ys.append(y)
    return fit_memory(np.concatenate(Xs), np.concatenate(ys), kind)


def test_scores(d, meta, gold, cfg, model=None):
    """Final test scores of a configuration: memory adjustment, then cross-query post-processing."""
    items, s = d["test_items"], d["test_final"]
    mc = cfg.get("memory")
    if mc and mc.get("a", 0) > 0:
        model = model or train_final_memory(d, meta, gold, mc.get("model", "hgb"))
        mem = Memory(known_memory(meta, gold, ["fit", "tune", "holdout"]), int(d["n_products"]))
        Qa, Qn = pad_meta(meta["test"])
        r, c, pm, _ = memory_entries(items, s, mem)
        m = pair_logodds([model], Qa, Qn, mem, r, pm, one_memory=False)[0]
        s = memory_adjust(items, s, (r, c), m, mc["a"], mc["b"])
    return post_scores(items, s, int(d["n_products"]), cfg.get("post", {"method": "none"}))


def save_csv(path, qids, item_ids, rankings):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["query_id", *(f"item_id_{i}" for i in range(1, 11))])
        for q, ranking in zip(qids, rankings):
            writer.writerow([q, *(item_ids[i] for i in ranking)])
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["apply"])
    p.add_argument("--dump", required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--config", required=True, help="JSON file: {memory: {a, q, model}, post: {method, ...}}")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    d, meta, gold, _ = load(args.dump, args.data)
    cfg = json.loads(Path(args.config).read_text())
    S = test_scores(d, meta, gold, cfg)
    save_csv(args.out, d["test_qids"], d["item_ids"], top_items(d["test_items"], S))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
