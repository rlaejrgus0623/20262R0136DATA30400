"""Bottleneck analysis of the final pipeline on the holdout parts (numbers only, for --ar-analysis).

Stages per part (real = 5-review holdout queries whose gold is never a training product; seen / unseen =
the same queries with 3 reviews, gold known / unknown as a training product):
  pool      gold in the union of every channel's top 100 (the initial candidates)
  fused     rank of the gold under the fused first-stage score over the pool
  cand      gold among the final-stage candidates (fused top 100 + training-product candidates)
  final     rank of the gold under the learned final stage
Models compared on the same queries: BM25, the fine-tuned bi-encoder, the fused first stage, ELECTRA
(first reranker), MiniLM (extra reranker), the second-pass ELECTRA and the final stage.
Review-count probe: can a classifier tell a 5-review query (real) from the same query with 3 reviews
(unseen proxy) from one final-stage feature group? On candidates common to both forms (controlled) and on
each form's own candidates (pipeline)."""
import numpy as np

from ranking import EXTRA_NAMES, STAGE_BASE, TEXT_NAMES, gold_ranks, weighted_scores

KS = (1, 5, 10, 20, 30, 50, 100)
STRUCT = ("known", "rr_rank", "best_meta", "meta_gap", "any_known", "rr_margin")


def _ranks(items, scores, gold):
    """1-based gold rank under scores (-inf = not scored -> inf)."""
    r = gold_ranks(items, scores, gold)
    order = np.argsort(-scores, axis=1, kind="stable")
    s_sorted = np.take_along_axis(scores, order, axis=1)
    ok = np.isfinite(r)
    pos = np.where(ok, r, 1).astype(int) - 1
    finite = np.isfinite(s_sorted[np.arange(len(r)), pos])
    return np.where(ok & finite, r, np.inf)


def _hist(r, edges):
    out = {}
    for a, b in edges:
        key = f"{a}" if a == b else (f"{a}_{b}" if np.isfinite(b) else f"{a}up")
        out[key] = round(float(np.mean((r >= a) & (r <= b))), 4)
    out["miss"] = round(float(np.mean(~np.isfinite(r))), 4)
    return out


def stage_report(ing, weights, final_rank):
    gold = np.asarray(ing["gold"])
    pools = ing["pools"]
    fused = weighted_scores(pools, ing["z"], ing["names"], weights)
    r_fused = _ranks(pools, fused, gold)
    in_pool = (pools == gold[:, None]).any(axis=1)
    in_cand = (ing["items_full"] == gold[:, None]).any(axis=1)
    rf = np.asarray(final_rank, dtype=float)
    out = {"pool": round(float(in_pool.mean()), 4), "cand": round(float(in_cand.mean()), 4)}
    for k in KS:
        out[f"fused_r{k}"] = round(float(np.mean(r_fused <= k)), 4)
        out[f"final_r{k}"] = round(float(np.mean(rf <= k)), 4)
    out["final_hist"] = _hist(rf, [(1, 1), (2, 5), (6, 10), (11, 15), (16, 20), (21, 30), (31, 50), (51, np.inf)])
    # error decomposition (shares of all queries; the first two are first-stage losses)
    out["err"] = {
        "not_in_pool": round(float(np.mean(~in_pool)), 4),
        "pool_not_cand": round(float(np.mean(in_pool & ~in_cand)), 4),
        "pool_fused_gt100": round(float(np.mean(in_pool & (r_fused > 100))), 4),
        "final_31up": round(float(np.mean(in_cand & (rf > 30))), 4),
        "final_11_30": round(float(np.mean((rf > 10) & (rf <= 30))), 4),
        "final_11_15": round(float(np.mean((rf > 10) & (rf <= 15))), 4),
        "final_2_10": round(float(np.mean((rf > 1) & (rf <= 10))), 4),
    }
    # per-model gold ranks on the same queries
    models = {"fused": r_fused, "final": rf}
    for name in ("bm25", "finetuned", "character", "category"):
        if name in ing["names"]:
            i = ing["names"].index(name)
            models[name] = _ranks(pools, np.where(pools >= 0, ing["z"][..., i].astype(np.float32), -np.inf), gold)
    it = ing["items_full"]
    valid = it >= 0
    models["electra"] = _ranks(it, np.where(valid, ing["ces_full"][0], -np.inf), gold)
    if len(ing["ces_full"]) > 1:
        models["minilm"] = _ranks(it, np.where(valid, ing["ces_full"][1], -np.inf), gold)
    if ing.get("r2_full") is not None:
        models["r2"] = _ranks(it, np.where(valid, ing["r2_full"], -np.inf), gold)
    if ing.get("r2c_full") is not None:
        models["r2c"] = _ranks(it, np.where(valid, ing["r2c_full"], -np.inf), gold)
    # queries the final stage ranks 11-30: is the gold inside the first reranker's top 30 (what a second
    # pass scores), i.e. reachable by a better second-pass model?
    mid = (rf > 10) & (rf <= 30)
    e = models["electra"]
    out["f11_30"] = {"n": int(mid.sum()), "in_electra30": int((mid & (e <= 30)).sum()),
                     "electra_le10": int((mid & (e <= 10)).sum()), "electra_11_30": int((mid & (e > 10) & (e <= 30)).sum()),
                     "electra_gt30": int((mid & (e > 30)).sum())}
    if "r2" in models:
        out["f11_30"]["r2_le10"] = int((mid & (models["r2"] <= 10)).sum())
    if "r2" in models and "r2c" in models:
        a, b = models["r2"] <= 10, models["r2c"] <= 10
        out["r2_vs_r2c"] = {"r2_r10": round(float(a.mean()), 4), "r2c_r10": round(float(b.mean()), 4),
                            "r2_only": int((a & ~b).sum()), "r2c_only": int((~a & b).sum()),
                            "oracle_r10": round(float((a | b).mean()), 4),
                            "r2_r1": round(float(np.mean(models["r2"] <= 1)), 4),
                            "r2c_r1": round(float(np.mean(models["r2c"] <= 1)), 4),
                            "corr": round(float(np.corrcoef(a, b)[0, 1]), 3) if a.std() > 0 and b.std() > 0 else 0.0}
    out["model_r10"] = {m: round(float(np.mean(r <= 10)), 4) for m, r in models.items()}
    out["model_r100"] = {m: round(float(np.mean(r <= 100)), 4) for m, r in models.items()
                         if m in ("bm25", "finetuned", "character", "category", "fused")}
    comp = [m for m in ("bm25", "finetuned", "fused", "electra", "minilm", "r2", "r2c", "final") if m in models]
    hits = {m: models[m] <= 10 for m in comp}
    H = np.stack([hits[m] for m in comp], axis=1)
    out["oracle_r10"] = round(float(H.any(axis=1).mean()), 4)
    out["oracle_r10_no_final"] = round(float(H[:, :-1].any(axis=1).mean()), 4)
    out["only"] = {m: int((H[:, j] & (H.sum(axis=1) == 1)).sum()) for j, m in enumerate(comp)}
    out["final_miss_other_hit"] = int((~hits["final"] & H[:, :-1].any(axis=1)).sum())
    c = np.corrcoef(H.T.astype(float))
    out["corr"] = {f"{comp[a]}_{comp[b]}": round(float(c[a, b]), 3)
                   for a in range(len(comp)) for b in range(a + 1, len(comp)) if np.isfinite(c[a, b])}
    return out


def feature_groups(n_base, n_extra, n_text, n_r2, n_r2c=0):
    """Column groups of the final-stage matrix in make_part order: stage_matrix, +x, text, second pass."""
    g = {"channels": list(range(0, 8)), "meta": list(range(8, 13)), "rerankers": [13, 14],
         "struct": list(range(15, 21))}
    c = n_base
    if n_extra:
        g["extra"] = list(range(c, c + n_extra))
        c += n_extra
    if n_text:
        g["text"] = list(range(c, c + n_text))
        c += n_text
    if n_r2:
        g["r2"] = list(range(c, c + n_r2))
        c += n_r2
    if n_r2c:
        g["r2c"] = list(range(c, c + n_r2c))
        c += n_r2c
    g["all"] = list(range(c))
    return g


def column_names(n_base, n_extra, n_text, n_r2, n_r2c=0):
    names = list(STAGE_BASE) + list(STRUCT)
    names += [f"ctx{j}" for j in range(n_base - len(names))]
    names += list(EXTRA_NAMES)[:n_extra] + list(TEXT_NAMES)[:n_text] + ["r2_z", "r2_rank", "r2_gap", "r2_scored"][:n_r2]
    names += ["r2c_z", "r2c_rank", "r2c_gap", "r2c_scored"][:n_r2c]
    return names


def length_probe(real, unseen, groups, names, per_query=30, seed=42):
    """ROC-AUC (query-grouped 5-fold CV) of telling real (5 reviews) from unseen proxy (3 reviews) rows."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    rng = np.random.default_rng(seed)
    out = {}
    n = len(real["items"])
    for setting in ("controlled", "pipeline"):
        Xs, ys, gs, known = [], [], [], []
        for q in range(n):
            a, b = real["items"][q], unseen["items"][q]
            if setting == "controlled":
                common = np.intersect1d(a[a >= 0], b[b >= 0])
                if len(common) == 0:
                    continue
                pick = rng.permutation(common)[:per_query]
                ia = [int(np.flatnonzero(a == x)[0]) for x in pick]
                ib = [int(np.flatnonzero(b == x)[0]) for x in pick]
            else:
                ia = rng.permutation(np.flatnonzero(a >= 0))[:per_query]
                ib = rng.permutation(np.flatnonzero(b >= 0))[:per_query]
            for X, idx, lab in ((real["X"], ia, 1), (unseen["X"], ib, 0)):
                Xs.append(X[q, idx]), ys.append(np.full(len(idx), lab)), gs.append(np.full(len(idx), q))
        X, y, g = np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs)
        out[f"{setting}_rows"] = int(len(y))
        for name, cols in groups.items():
            pred = np.zeros(len(y))
            for tr, te in GroupKFold(5).split(X, y, g):
                m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, random_state=seed)
                m.fit(X[tr][:, cols], y[tr])
                pred[te] = m.predict_proba(X[te][:, cols])[:, 1]
            out[f"{setting}_{name}"] = round(float(roc_auc_score(y, pred)), 4)
        if setting == "controlled":
            single = {}
            for j, nm in enumerate(names[:X.shape[1]]):
                if np.std(X[:, j]) > 0:
                    a = roc_auc_score(y, X[:, j])
                    single[nm] = round(float(max(a, 1 - a)), 4)
            out["single_top"] = dict(sorted(single.items(), key=lambda kv: -kv[1])[:12])
    return out


def known_bias(real, unseen, real_scores, unseen_scores, known_items):
    """How the final stage treats training products in the 5- vs 3-review form of the same queries:
    top-10 / top-1 training-product share and, on common candidates, the mean within-query z-score of the
    final score of training products minus that of other products."""
    out = {}
    for tag, p, s in (("real", real, real_scores), ("unseen", unseen, unseen_scores)):
        it = p["items"]
        valid = it >= 0
        known = np.isin(it, known_items) & valid
        order = np.argsort(-s, axis=1, kind="stable")
        top = np.take_along_axis(known, order, axis=1)
        out[f"{tag}_top1_known"] = round(float(top[:, 0].mean()), 4)
        out[f"{tag}_top10_known"] = round(float(top[:, :10].mean()), 4)
        z = np.where(valid, s, np.nan)
        z = (z - np.nanmean(z, axis=1, keepdims=True)) / (np.nanstd(z, axis=1, keepdims=True) + 1e-6)
        out[f"{tag}_z_known_minus_other"] = round(float(np.nanmean(np.where(known, z, np.nan))
                                                        - np.nanmean(np.where(valid & ~known, z, np.nan))), 4)
    return out


def duplicate_top1(top1, gold=None):
    """Share of queries whose top-1 product is also another query's top-1 (and, with gold, the top-1
    accuracy of duplicated vs unique top-1 queries). Golds of the 20,000 training queries are all different."""
    vals, inv, cnt = np.unique(np.asarray(top1), return_inverse=True, return_counts=True)
    dup = cnt[inv] > 1
    out = {"dup_share": round(float(dup.mean()), 4), "distinct_share": round(float(len(vals) / len(top1)), 4)}
    if gold is not None:
        ok = np.asarray(top1) == np.asarray(gold)
        out["acc_dup"] = round(float(ok[dup].mean()), 4) if dup.any() else 0.0
        out["acc_unique"] = round(float(ok[~dup].mean()), 4) if (~dup).any() else 0.0
    return out
