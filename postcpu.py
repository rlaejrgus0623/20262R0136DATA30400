"""CPU-only extensions of the run-047 post stage (joint.py stays as it is, so 047 reproduces unchanged).

Options, all off by default (an empty config gives exactly joint.py's result):
1. memory features: the 17 features of joint.py plus optional groups computed from the same reviews'
   metadata and their word counts (no text content is used beyond the count):
     words        log(1 + word count): mean / median / pair-mean / pair-min distance, kernel likelihood
     year_std     |std of review years (query) - std (known)|
     time_helpful agreement of time order and helpful-vote order inside each set, |diff| and product
     verified_len words of verified minus unverified reviews, per set, |diff|
     range        overlap of the two date ranges (intersection / union) and the gap between them
     joint        energy distance between the two sets in the standardised 5-d metadata space
2. memory evidence mode: "3v2" (joint.py: mean over paired 3-review / 2-review subsets), "full" (all
   query reviews against all known reviews, one round) or "mix" (mean of the two log-odds).
3. memory offset b: "fixed" (absolute log-odds, joint.py) or "test_quantile" (the quantile of the test
   log-odds at the rank b had among the tune seen-proxy log-odds).
4. category prior for training-product candidates: + lam * log(C / n_c), n_c = number of training
   products of the candidate's category, applied before the memory z-scoring ("pre_mem"), between memory
   and competition ("pre_bp") or after competition ("post_bp").
5. belief propagation with or without the per-query standardisation of the scores.

`python postcpu.py apply --dump final_scores.npz --data data --config cfg.json --out file.csv`
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import joint
from ranking import _row_z, postprocess, top_items

SEED = joint.SEED
GROUPS = ("words", "year_std", "time_helpful", "verified_len", "range", "joint")
GROUP_SIZE = {"base": 17, "words": 5, "year_std": 1, "time_helpful": 2, "verified_len": 1, "range": 2, "joint": 1}
WORD_BW = 0.5


# ----------------------------------------------------------------------------- metadata
def review_meta5(revs):
    """(n_reviews, 5): joint.review_meta columns + log(1 + word count)."""
    m = joint.review_meta(revs)
    w = np.array([np.log1p(len(str(r.get("text") or "").split())) for r in revs], dtype=np.float64)
    return np.concatenate([m, w.reshape(-1, 1)], axis=1)


def pad_meta5(meta_list, width=5):
    arr = np.zeros((len(meta_list), width, 5))
    n = np.zeros(len(meta_list), dtype=np.int64)
    for j, m in enumerate(meta_list):
        n[j] = len(m)
        if len(m):
            arr[j] = m[np.arange(width) % len(m)]
    return arr, n


class Memory5:
    def __init__(self, by_product, n_products, width=5):
        keys = sorted(by_product)
        self.pos = np.full(n_products, -1, dtype=np.int64)
        self.pos[keys] = np.arange(len(keys))
        self.arr, self.n = pad_meta5([by_product[k] for k in keys], width)


def _sign_agree(t, h):
    """Mean over pairs of sign(dt * dh) inside each set: +1 = later reviews have more votes."""
    dt = np.sign(t[:, :, None] - t[:, None, :])
    dh = np.sign(h[:, :, None] - h[:, None, :])
    n = t.shape[1]
    off = ~np.eye(n, dtype=bool)
    return (dt * dh)[:, off].mean(1)


def _verified_len(v, w):
    num_v, num_u = v.sum(1), (1 - v).sum(1)
    lv = (v * w).sum(1) / np.maximum(num_v, 1)
    lu = ((1 - v) * w).sum(1) / np.maximum(num_u, 1)
    return np.where((num_v > 0) & (num_u > 0), lv - lu, 0.0)


def _energy(Q, M):
    scale = np.array([365.0, 1.0, 1.0, 1.0, 1.0])
    q, m = Q / scale, M / scale
    d = lambda a, b: np.sqrt(((a[:, :, None, :] - b[:, None, :, :]) ** 2).sum(-1))
    return 2 * d(q, m).mean((1, 2)) - d(q, q).mean((1, 2)) - d(m, m).mean((1, 2))


def memory_features5(Q, M, groups=()):
    """Q (P, nq, 5), M (P, nm, 5) -> (P, 17 + extra): joint.memory_features plus the chosen groups."""
    cols = [joint.memory_features(Q[..., :4], M[..., :4])]
    if "words" in groups:
        q, m = Q[..., 4], M[..., 4]
        d = np.abs(q[:, :, None] - m[:, None, :])
        kde = np.log(np.exp(-0.5 * (d / WORD_BW) ** 2).mean(2) + 1e-4).mean(1)
        cols.append(np.stack([np.abs(q.mean(1) - m.mean(1)), np.abs(np.median(q, 1) - np.median(m, 1)),
                              d.mean((1, 2)), d.min((1, 2)), kde], axis=1))
    if "year_std" in groups:
        cols.append(np.abs(Q[..., 0].std(1) - M[..., 0].std(1))[:, None] / 365.0)
    if "time_helpful" in groups:
        aq, am = _sign_agree(Q[..., 0], Q[..., 1]), _sign_agree(M[..., 0], M[..., 1])
        cols.append(np.stack([np.abs(aq - am), aq * am], axis=1))
    if "verified_len" in groups:
        cols.append(np.abs(_verified_len(Q[..., 3], Q[..., 4]) - _verified_len(M[..., 3], M[..., 4]))[:, None])
    if "range" in groups:
        q0, q1, m0, m1 = Q[..., 0].min(1), Q[..., 0].max(1), M[..., 0].min(1), M[..., 0].max(1)
        inter = np.maximum(0.0, np.minimum(q1, m1) - np.maximum(q0, m0))
        union = np.maximum(q1, m1) - np.minimum(q0, m0) + 1.0
        gap = np.maximum(0.0, np.maximum(q0, m0) - np.minimum(q1, m1))
        cols.append(np.stack([inter / union, np.log1p(gap)], axis=1))
    if "joint" in groups:
        cols.append(_energy(Q, M)[:, None])
    return np.concatenate(cols, axis=1)


def n_features(groups):
    return 17 + sum(GROUP_SIZE[g] for g in groups)


# ----------------------------------------------------------------------------- memory pairs
def pair_blocks5(Qa, Qn, mem, pr, pm, one_memory, groups=(), mode="3v2", seed=SEED, rounds=None):
    """As joint.pair_blocks, on 5-column metadata. mode "full": one round, every query review against
    every known review."""
    if mode == "full":
        keys = np.stack([Qn[pr], mem.n[pm]], axis=1)
        for cq, cm in np.unique(keys, axis=0):
            sel = np.flatnonzero((keys[:, 0] == cq) & (keys[:, 1] == cm))
            qi, mi = np.arange(int(cq)), np.arange(int(cm))
            yield sel, memory_features5(Qa[pr[sel]][:, qi], mem.arr[pm[sel]][:, mi], groups).astype(np.float32)
        return
    rng = np.random.default_rng(seed)
    offq = rng.integers(0, 1 << 30, len(pr))
    offm = rng.integers(0, 1 << 30, len(pr))
    keys = np.stack([Qn[pr], mem.n[pm]], axis=1)
    for cq, cm in np.unique(keys, axis=0):
        sel = np.flatnonzero((keys[:, 0] == cq) & (keys[:, 1] == cm))
        CQ, CM = joint._combos(int(cq), 3), joint._combos(int(cm), 2)
        R = min(max(len(CQ), 1 if one_memory else len(CM)), joint.N_SUBSETS)
        if rounds is not None:
            R = min(R, rounds)
        for j in range(R):
            qi = CQ[(j + offq[sel]) % len(CQ)]
            mi = CM[(offm[sel] + (0 if one_memory else j)) % len(CM)]
            yield sel, memory_features5(Qa[pr[sel][:, None], qi], mem.arr[pm[sel][:, None], mi], groups).astype(np.float32)


def pair_logodds5(models, Qa, Qn, mem, pr, pm, one_memory, groups=(), mode="3v2", seed=SEED):
    if mode == "mix":
        a = pair_logodds5(models, Qa, Qn, mem, pr, pm, one_memory, groups, "3v2", seed)
        b = pair_logodds5(models, Qa, Qn, mem, pr, pm, one_memory, groups, "full", seed)
        return (a + b) / 2
    tot = np.zeros((len(models), len(pr)))
    cnt = np.zeros(len(pr))
    for sel, X in pair_blocks5(Qa, Qn, mem, pr, pm, one_memory, groups, mode, seed):
        for k, model in enumerate(models):
            p = np.clip(model.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
            tot[k, sel] += np.log(p / (1 - p))
        cnt[sel] += 1
    return tot / np.maximum(cnt, 1)


def training_pairs5(Qa, Qn, mem, items, scores, gold, rows, groups=(), seed=SEED):
    """joint.training_pairs with the chosen feature groups (same pairs, same random subsets)."""
    rows = np.asarray(list(rows))
    r, c, pm, it = joint.memory_entries(items[rows], scores[rows], mem)
    has_gold = np.isin(np.arange(len(rows)), r[it == gold[rows][r]])
    keep = has_gold[r]
    r, pm, it = r[keep], pm[keep], it[keep]
    y = (it == gold[rows][r]).astype(int)
    X = np.zeros((len(r), n_features(groups)), np.float32)
    for sel, Xb in pair_blocks5(Qa, Qn, mem, rows[r], pm, one_memory=True, groups=groups, seed=seed, rounds=1):
        X[sel] = Xb
    return X, y, rows[r]


# ----------------------------------------------------------------------------- data
def load(dump_path, data_dir):
    """joint.load plus 5-column metadata and each training product's category."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent / "autoresearch"))
    import bench

    d, _, gold, index = joint.load(dump_path, data_dir)
    data_dir = Path(data_dir)
    train = json.loads((data_dir / "train_gold.json").read_text(encoding="utf-8"))
    test = json.loads((data_dir / "test_queries.json").read_text(encoding="utf-8"))
    fit, tune, hold = bench.splits(train)
    meta = {"fit": [review_meta5(r["reviews"]) for r in fit], "tune": [review_meta5(r["reviews"]) for r in tune],
            "holdout": [review_meta5(r["reviews"]) for r in hold], "test": [review_meta5(r["reviews"]) for r in test]}
    cat_of = np.full(int(d["n_products"]), -1, dtype=np.int64)
    names = sorted({r["category_path"] for r in train})
    cid = {c: i for i, c in enumerate(names)}
    for r in train:
        cat_of[index[r["item_id"]]] = cid[r["category_path"]]
    return d, meta, gold, index, cat_of, names


def known_memory5(meta, gold, splits):
    return joint.known_memory(meta, gold, splits)


def part_memory5(meta, gold, split, kind, fit_mem):
    return joint.part_memory(meta, gold, split, kind, fit_mem)


def part_queries5(meta, split, kind):
    return pad_meta5([m if kind == "real" else m[:3] for m in meta[split]])


def fit_memory5(X, y, kind="hgb"):
    return joint.fit_memory(X, y, kind)


def train_final_memory5(d, meta, gold, kind="hgb", groups=(), splits=("tune", "holdout")):
    n_products = int(d["n_products"])
    fit_mem = known_memory5(meta, gold, ["fit"])
    Xs, ys = [], []
    for sp in splits:
        Qa, Qn = part_queries5(meta, sp, "seen")
        mem = Memory5(part_memory5(meta, gold, sp, "seen", fit_mem), n_products)
        X, y, _ = training_pairs5(Qa, Qn, mem, d[f"val_seen_{sp}_items"], d[f"val_seen_{sp}_scores"], gold[sp],
                                  range(len(Qn)), groups)
        Xs.append(X)
        ys.append(y)
    return fit_memory5(np.concatenate(Xs), np.concatenate(ys), kind)


# ----------------------------------------------------------------------------- score adjustments
def category_prior(items, known, cat_of, n_c, lam, C):
    """lam * log(C / n_c) for training-product candidates, 0 elsewhere."""
    it = np.maximum(items, 0)
    c = cat_of[it]
    ok = (items >= 0) & known[it] & (c >= 0)
    val = np.where(ok, np.log(C / np.maximum(n_c[np.maximum(c, 0)], 1)), 0.0)
    return lam * val


def add_finite(S, add):
    return np.where(np.isfinite(S), S + add, S)


def pre_mem_prior(items, scores, prior):
    """The prior on the raw final-stage scale (prior x the query's score spread), before the memory
    step's z-scoring, so lam means the same number of standard deviations as after it."""
    valid = (items >= 0) & np.isfinite(scores)
    sd = np.nanstd(np.where(valid, scores, np.nan), axis=1, keepdims=True)
    return np.where(valid, scores + prior * sd, scores)


def bp_scores5(pools, scores, K=50, T=1.0, iters=(32,), damping=0.5, eps=0.0, null=None, betas=(1.0,),
               standardize=True):
    """joint.bp_scores. standardize=False skips BP's own per-query z-scoring: the incoming scores
    (already z + a (m - b) after the memory step, plus any prior) are used as they are, so the memory
    and prior offsets keep their size instead of being shrunk by the row's new spread."""
    if standardize:
        return joint.bp_scores(pools, scores, K, T, iters, damping, eps, null, betas)
    orig = joint._row_z
    joint._row_z = lambda p, s: ((p >= 0) & np.isfinite(s), np.where((p >= 0) & np.isfinite(s), s, np.nan))
    try:
        return joint.bp_scores(pools, scores, K, T, iters, damping, eps, null, betas)
    finally:
        joint._row_z = orig


def post_scores5(items, scores, n_products, cfg):
    m = cfg.get("method", "none")
    if m in ("none", "dsm", "comp"):
        return postprocess(items, scores, n_products, m, cfg.get("tau", 1.0), cfg.get("weight", 0.0))
    res = bp_scores5(items, scores, K=cfg["K"], T=cfg["T"], iters=(cfg["iters"],), damping=cfg["damping"],
                     eps=cfg.get("eps", 0.0), null=cfg.get("null"), betas=(cfg["beta"],),
                     standardize=cfg.get("standardize", True))
    return res[(cfg["iters"], cfg["beta"])]


def test_scores5(d, meta, gold, cat_of, cfg, model=None):
    """Final test scores of a configuration (an empty "prior" and 3v2 / fixed b / no extra groups give
    exactly joint.test_scores)."""
    items, raw = d["test_items"], d["test_final"]
    n_products = int(d["n_products"])
    known = np.zeros(n_products, bool)
    known[d["gold_all"]] = True
    pr = cfg.get("prior") or {}
    n_c = np.bincount(cat_of[known & (cat_of >= 0)], minlength=int(cat_of.max()) + 1)
    s = raw
    if pr.get("lam") and pr.get("where") == "pre_mem":
        s = pre_mem_prior(items, s, category_prior(items, known, cat_of, n_c, pr["lam"], pr["C"]))
    mc = cfg.get("memory")
    if mc and mc.get("a", 0) > 0:
        groups = tuple(mc.get("groups", ()))
        model = model or train_final_memory5(d, meta, gold, mc.get("model", "hgb"), groups)
        mem = Memory5(known_memory5(meta, gold, ["fit", "tune", "holdout"]), n_products)
        Qa, Qn = pad_meta5(meta["test"])
        r, c, pm, _ = joint.memory_entries(items, raw, mem)   # memory candidates: top 50 of the stage score
        m = pair_logodds5([model], Qa, Qn, mem, r, pm, False, groups, mc.get("mode", "3v2"))[0]
        b = mc["b"]
        if mc.get("b_mode") == "test_quantile":
            b = float(np.quantile(m, mc["b_rank"]))
        s = joint.memory_adjust(items, s, (r, c), m, mc["a"], b)
    else:
        valid, z = _row_z(items, s)
        s = np.where(valid, z, -np.inf)
    if pr.get("lam") and pr.get("where") == "pre_bp":
        s = add_finite(s, category_prior(items, known, cat_of, n_c, pr["lam"], pr["C"]))
    S = post_scores5(items, s, n_products, cfg.get("post", {"method": "none"}))
    if pr.get("lam") and pr.get("where") == "post_bp":
        S = add_finite(S, category_prior(items, known, cat_of, n_c, pr["lam"], pr["C"]))
    return S


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["apply"])
    p.add_argument("--dump", required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    d, meta, gold, _, cat_of, _ = load(args.dump, args.data)
    cfg = json.loads(Path(args.config).read_text())
    S = test_scores5(d, meta, gold, cat_of, cfg)
    joint.save_csv(args.out, d["test_qids"], d["item_ids"], top_items(d["test_items"], S))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
