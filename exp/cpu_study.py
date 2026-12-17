"""CPU study on top of run 047: category prior, memory calibration, extra memory features, BP
recalibration, their combination and a blend with 047. Uses only the saved final-stage scores
(final_scores.npz of run 045) and the data files; no GPU, no neural model. Numbers only go to
aux.json (no review text, no product or category names).

Validation is the one of exp/joint_eval.py (run 047): memory models trained on tune seen proxies with
5-fold out-of-fold log-odds on tune, the tune model on holdout; every validation part competes with all
test queries (scored by the matching validation final-stage model). Choices on tune J (seen may not drop
by more than 0.5 pt against 047), holdout only for the selected configurations.

The category prior's mechanism (the test set having about C queries per category) does not exist in the
product-level validation split, where queries per category follow n_c. Its effect is therefore also
measured on a simulation H: validation parts subsampled to at most k queries per gold category, which
makes P(gold = a given known product) proportional to 1/n_c as it would be under the hypothesis. Numbers
under H are labelled "sim" and are not evidence that the hypothesis holds.

python exp/cpu_study.py --dump final_scores.npz --data data --out cpu_out [--ref047 2025320333_final.csv]
"""
import argparse
import filecmp
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import joint  # noqa: E402
import postcpu as pc  # noqa: E402
from ranking import gold_ranks, paired, top_items  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dump", required=True)
p.add_argument("--data", default="data")
p.add_argument("--out", required=True)
p.add_argument("--ref047", default=None, help="047 submission CSV, for the byte-identity check")
p.add_argument("--quick", action="store_true", help="small grids (synthetic test)")
args = p.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
aux, timing = {}, {}


def tick(name, t):
    timing[name] = round(time.time() - t, 1)
    print(f"[{time.strftime('%H:%M:%S')}] {name}: {timing[name]} s", flush=True)
    return time.time()


t = time.time()
d, meta, gold, index, cat_of, cat_names = pc.load(args.dump, args.data)
n_products = int(d["n_products"])
item_ids, test_qids = d["item_ids"], d["test_qids"]
T_items = d["test_items"]
KINDS, SPLITS = ("real", "seen", "unseen"), ("tune", "holdout")
FULL = len(T_items)
perm = np.random.default_rng(42).permutation(FULL)
fold = np.random.default_rng(42).permutation(len(gold["tune"])) % 5
known_all = np.zeros(n_products, bool)
known_all[d["gold_all"]] = True
known_fit = np.zeros(n_products, bool)
known_fit[d["gold_fit"]] = True
n_cat = int(cat_of.max()) + 1
val = {(k, s): (d[f"val_{k}_{s}_items"], d[f"val_{k}_{s}_scores"], gold[s]) for k in KINDS for s in SPLITS}
T_raw = {"tune": d["test_folds"], "holdout": d["test_tune"]}
SEEN_GUARD = 0.005
t = tick("load", t)


def J(r):
    return 0.54 * r["real"] + 0.46 * r["seen"]


def Jp(r):
    return 0.54 * r["unseen"] + 0.46 * r["seen"]


def known_for(kind, split):
    if kind != "seen":
        return known_fit
    k = known_fit.copy()
    k[gold[split]] = True
    return k


NC = {}


def n_c_of(known):
    key = hash(np.flatnonzero(known).tobytes())
    if key not in NC:
        NC[key] = np.bincount(cat_of[known & (cat_of >= 0)], minlength=n_cat)
    return NC[key]


def pad(a, w, fill):
    if a.shape[1] == w:
        return a
    out = np.full((len(a), w), fill, dtype=a.dtype)
    out[:, :a.shape[1]] = a
    return out


def changed(a, b):
    return float((np.sort(a, axis=1) != np.sort(b, axis=1)).any(axis=1).mean())


# ================================================================ S1: category structure (dump + data)
n_c_all = n_c_of(known_all)
aux["s1.n_categories"] = n_cat
for q in (0.1, 0.25, 0.5, 0.75, 0.9):
    aux[f"s1.n_c.q{int(q * 100)}"] = float(np.quantile(n_c_all[n_c_all > 0], q))
aux["s1.n_c.max"] = int(n_c_all.max())
aux["s1.test_per_category_if_flat"] = FULL / max(int((n_c_all > 0).sum()), 1)
# 047-free view of the stage ranking: share of test top-1 that are training products, by n_c of their category
raw_top1 = top_items(T_items, d["test_final"])[:, 0]
BUCKETS = ((0, 20), (20, 35), (35, 60), (60, 100), (100, 190), (190, 10**9))


def bucket_of(items):
    c = cat_of[np.maximum(items, 0)]
    nc = np.where(c >= 0, n_c_all[np.maximum(c, 0)], 0)
    return nc


for lo, hi in BUCKETS:
    nc_cat = n_c_all
    sel_cat = (nc_cat > lo) & (nc_cat <= hi)
    aux[f"s1.cats.n_c_{lo}_{hi}"] = int(sel_cat.sum())
    kn1 = known_all[raw_top1]
    b1 = bucket_of(raw_top1)
    sel = kn1 & (b1 > lo) & (b1 <= hi)
    # known top-1 per category in this bucket: flat if the test has ~C queries per category
    aux[f"s1.stage_known_top1_per_cat.n_c_{lo}_{hi}"] = float(sel.sum() / max(sel_cat.sum(), 1))
t = tick("s1_category", t)

# ================================================================ memory variants
MV = {}


def mem_variant(groups=(), kind="hgb", mode="3v2", need_test=False):
    """Log-odds of every validation part's memory entries (tune out-of-fold), and optionally of the test
    competitors (tune model for the tune context, tune model for holdout, as in run 047)."""
    key = (tuple(groups), kind, mode)
    if key not in MV:
        t1 = time.time()
        fit_mem = pc.known_memory5(meta, gold, ["fit"])
        Qa, Qn = pc.part_queries5(meta, "tune", "seen")
        mem = pc.Memory5(pc.part_memory5(meta, gold, "tune", "seen", fit_mem), n_products)
        X, y, g = pc.training_pairs5(Qa, Qn, mem, *val[("seen", "tune")][:2], gold["tune"],
                                     range(len(Qn)), groups)
        folds = [pc.fit_memory5(X[fold[g] != f], y[fold[g] != f], kind) for f in range(5)]
        tune_model = pc.fit_memory5(X, y, kind)
        from sklearn.metrics import roc_auc_score
        oof = np.zeros(len(y))
        for f in range(5):
            sel = fold[g] == f
            oof[sel] = folds[f].predict_proba(X[sel])[:, 1]
        res = {"auc": float(roc_auc_score(y, oof)), "tune_model": tune_model, "val": {}, "ent": {}}
        for (k, s), (items, scores, _) in val.items():
            m = pc.Memory5(pc.part_memory5(meta, gold, s, k, fit_mem), n_products)
            r, c, pm, _ = joint.memory_entries(items, scores, m)
            qa, qn = pc.part_queries5(meta, s, k)
            if s == "tune":
                lo = np.zeros(len(r))
                for f in range(5):
                    sel = fold[r] == f
                    lo[sel] = pc.pair_logodds5([folds[f]], qa, qn, m, r[sel], pm[sel], True, groups, mode)[0]
            else:
                lo = pc.pair_logodds5([tune_model], qa, qn, m, r, pm, True, groups, mode)[0]
            res["val"][(k, s)], res["ent"][(k, s)] = lo, (r, c)
        # review-count probe: same holdout queries and known competitors, 5 reviews (real) vs 3 (unseen)
        er, ec = res["ent"][("real", "holdout")]
        ur, uc = res["ent"][("unseen", "holdout")]
        a = {(int(q), int(i)): x for q, i, x in zip(er, val[("real", "holdout")][0][er, ec], res["val"][("real", "holdout")])}
        b = {(int(q), int(i)): x for q, i, x in zip(ur, val[("unseen", "holdout")][0][ur, uc], res["val"][("unseen", "holdout")])}
        common = sorted(set(a) & set(b))
        if len(common) > 10:
            av, bv = np.array([a[c] for c in common]), np.array([b[c] for c in common])
            res["probe"] = float(roc_auc_score(np.r_[np.ones(len(av)), np.zeros(len(bv))], np.r_[av, bv]))
            res["probe_std_ratio"] = float(av.std() / (bv.std() + 1e-9))
        MV[key] = res
        tick(f"memory {key}", t1)
    res = MV[key]
    if need_test and "test" not in res:
        t1 = time.time()
        tmem = pc.Memory5(pc.known_memory5(meta, gold, ["fit", "tune", "holdout"]), n_products)
        TQa, TQn = pc.pad_meta5(meta["test"])
        res["test"] = {}
        for s in SPLITS:
            r, c, pm, _ = joint.memory_entries(T_items, T_raw[s], tmem)
            lo = pc.pair_logodds5([res["tune_model"]], TQa, TQn, tmem, r, pm, False, tuple(key[0]), key[2])[0]
            res["test"][s] = ((r, c), lo)
        tick(f"memory test {key}", t1)
    return res


def mkey(mc):
    return (tuple(mc.get("groups", ())), mc.get("model", "hgb"), mc.get("mode", "3v2"))


def b_for(mc, lo):
    """Memory offset: absolute (fixed) or the same quantile rank within this part's own log-odds."""
    if mc.get("b_mode") == "test_quantile" and len(lo):
        return float(np.quantile(lo, mc["b_rank"]))
    return mc["b"]


# ================================================================ scoring of one configuration
def adjusted(k, s, cfg, rows=None):
    items, scores, _ = val[(k, s)]
    kn = known_for(k, s)
    pr, mc = cfg.get("prior") or {}, cfg.get("memory")
    prior = pc.category_prior(items, kn, cat_of, n_c_of(kn), pr["lam"], pr["C"]) if pr.get("lam") else None
    sc = pc.pre_mem_prior(items, scores, prior) if prior is not None and pr["where"] == "pre_mem" else scores
    if mc and mc.get("a", 0) > 0:
        mv = mem_variant(*mkey(mc))
        (r, c), lo = mv["ent"][(k, s)], mv["val"][(k, s)]
        out = joint.memory_adjust(items, sc, (r, c), lo, mc["a"], b_for(mc, lo))
    else:
        out = joint.memory_adjust(items, sc, ([], []), np.zeros(0), 0, 0)
    if prior is not None and pr["where"] == "pre_bp":
        out = pc.add_finite(out, prior)
    if rows is not None:
        return items[rows], out[rows], prior[rows] if prior is not None else None
    return items, out, prior


def adjusted_test(s, cfg):
    pr, mc = cfg.get("prior") or {}, cfg.get("memory")
    prior = pc.category_prior(T_items, known_all, cat_of, n_c_all, pr["lam"], pr["C"]) if pr.get("lam") else None
    sc = pc.pre_mem_prior(T_items, T_raw[s], prior) if prior is not None and pr["where"] == "pre_mem" else T_raw[s]
    if mc and mc.get("a", 0) > 0:
        (r, c), lo = mem_variant(*mkey(mc), need_test=True)["test"][s]
        out = joint.memory_adjust(T_items, sc, (r, c), lo, mc["a"], b_for(mc, lo))
    else:
        out = joint.memory_adjust(T_items, sc, ([], []), np.zeros(0), 0, 0)
    if prior is not None and pr["where"] == "pre_bp":
        out = pc.add_finite(out, prior)
    return out, prior


TCACHE = {}


def test_part(s, cfg):
    key = (s, json.dumps({"memory": cfg.get("memory"), "prior": cfg.get("prior")}, sort_keys=True))
    if key not in TCACHE:
        if len(TCACHE) > 6:
            TCACHE.clear()
        TCACHE[key] = adjusted_test(s, cfg)
    return TCACHE[key]


def run(k, s, cfg, n=FULL, rows=None, extra=None, posts=None):
    """Gold ranks of validation part (k, s) (optionally only `rows`) competing with n test queries.
    posts: list of post configurations evaluated on the same context (BP multi-beta reuse)."""
    vi, vs, vp = adjusted(k, s, cfg, rows)
    nv = len(vi)
    g = val[(k, s)][2] if rows is None else val[(k, s)][2][rows]
    items, sc, pri = vi, vs, vp
    if n:
        ta, tp = test_part(s, cfg)
        sel = perm[:n]
        w = max(vi.shape[1], T_items.shape[1])
        items = np.concatenate([pad(vi, w, -1), pad(T_items[sel], w, -1)])
        sc = np.concatenate([pad(vs, w, -np.inf), pad(ta[sel], w, -np.inf)])
        if vp is not None:
            pri = np.concatenate([pad(vp, w, 0.0), pad(tp[sel], w, 0.0)])
    if extra is not None:
        items, sc = np.concatenate([items, extra[0]]), np.concatenate([sc, extra[1]])
        if pri is not None:
            pri = np.concatenate([pri, np.zeros(extra[0].shape)])
    pr = cfg.get("prior") or {}
    out = []
    for post in (posts or [cfg.get("post", {"method": "none"})]):
        if post.get("method") == "bp":
            res = pc.bp_scores5(items, sc, K=post["K"], T=post["T"], iters=(post["iters"],), damping=post["damping"],
                                eps=post.get("eps", 0.0), null=post.get("null"), betas=tuple(post.get("betas") or (post["beta"],)),
                                standardize=post.get("standardize", True))
            Ss = [(b, res[(post["iters"], b)]) for b in (post.get("betas") or (post["beta"],))]
        else:
            Ss = [(None, pc.post_scores5(items, sc, n_products, post))]
        for b, S in Ss:
            if pri is not None and pr.get("where") == "post_bp":
                S = pc.add_finite(S, pri)
            out.append((b, gold_ranks(items[:nv], S[:nv], g), top_items(items[:nv], S[:nv])))
    return out if posts else out[0][1:]


def recalls(s, cfg, rows=None, n=FULL):
    return {k: float((run(k, s, cfg, n, None if rows is None else rows.get(k))[0] <= 10).mean()) for k in KINDS}


def recalls_multi(s, cfg, posts, rows=None):
    """{beta: recalls} for one BP configuration with several betas."""
    per = {k: run(k, s, cfg, FULL, None if rows is None else rows.get(k), posts=posts) for k in KINDS}
    return [{k: float((per[k][i][1] <= 10).mean()) for k in KINDS} for i in range(len(per["real"]))]


# ================================================================ S0: run 047 in this framework
CFG047 = json.loads((ROOT / "configs" / "final_joint.json").read_text())
B047 = CFG047["memory"]["b"]
M047 = {"model": "hgb", "a": CFG047["memory"]["a"], "b": B047}
P047 = dict(CFG047["post"])
C047 = {"memory": M047, "post": P047}
NONE = {"method": "none"}
r047 = {s: recalls(s, C047) for s in SPLITS}
for s in SPLITS:
    for k in KINDS:
        aux[f"s0.{s}.{k}"] = r047[s][k]
    aux[f"s0.{s}.J"], aux[f"s0.{s}.Jp"] = J(r047[s]), Jp(r047[s])
mv0 = mem_variant()
aux["s0.mem_pair_auc"] = mv0["auc"]
aux["s0.probe_auc_5_vs_3"] = mv0.get("probe", -1.0)
t = tick("s0_047", t)


def better(r, ref):
    return r["seen"] >= ref["seen"] - SEEN_GUARD


# ================================================================ S2: category prior
LAMS = (0.25, 0.5, 1.0) if args.quick else (0.25, 0.5, 0.75, 1.0, 1.5)
WHERE = ("pre_bp", "post_bp", "pre_mem")
CS = (40.0,) if args.quick else (20.0, 40.0, 80.0)


def sim_rows(s, k_cap, seed=42):
    """At most k_cap queries per gold category in each validation part (simulation H)."""
    rng = np.random.default_rng(seed)
    g = gold[s]
    cats = cat_of[g]
    order = rng.permutation(len(g))
    seen_c = {}
    keep = []
    for i in order:
        c = int(cats[i])
        if seen_c.get(c, 0) < k_cap:
            seen_c[c] = seen_c.get(c, 0) + 1
            keep.append(i)
    keep = np.sort(np.array(keep, dtype=np.int64))
    return {k: keep for k in KINDS}


SIMS = {f"k{kc}": {s: sim_rows(s, kc) for s in SPLITS} for kc in ((2,) if args.quick else (2, 3))}
prior_res = []
base_sim = {nm: recalls("tune", C047, rows=SIMS[nm]["tune"]) for nm in SIMS}
for nm in SIMS:
    aux[f"s2.sim.{nm}.047.tune.J"] = J(base_sim[nm])
    aux[f"s2.sim.{nm}.n_rows"] = int(len(SIMS[nm]["tune"]["real"]))
for where in WHERE:
    for C in (CS if where == "pre_bp" else (40.0,)):
        for lam in (LAMS if where != "pre_mem" else (0.5, 1.0)):
            cfg = dict(C047, prior={"lam": lam, "C": C, "where": where})
            r = recalls("tune", cfg)
            rs = {nm: recalls("tune", cfg, rows=SIMS[nm]["tune"]) for nm in SIMS}
            prior_res.append((cfg, r, rs))
for i, (cfg, r, rs) in enumerate(prior_res):
    pr = cfg["prior"]
    tag = f"s2.{pr['where']}.C{int(pr['C'])}.lam{pr['lam']}"
    aux[f"{tag}.tune.J"], aux[f"{tag}.tune.real"], aux[f"{tag}.tune.seen"] = J(r), r["real"], r["seen"]
    aux[f"{tag}.tune.unseen"] = r["unseen"]
    for nm in SIMS:
        aux[f"{tag}.sim.{nm}.tune.J"] = J(rs[nm])
        aux[f"{tag}.sim.{nm}.tune.seen"] = rs[nm]["seen"]
# best on standard tune (real evidence) and best under simulation H (hypothesis-dependent)
std_ok = [x for x in prior_res if better(x[1], r047["tune"])]
PRIOR_STD = max(std_ok, key=lambda x: J(x[1]))[0]["prior"] if std_ok else None
if PRIOR_STD and J(max(std_ok, key=lambda x: J(x[1]))[1]) <= J(r047["tune"]) + 0.0015:
    PRIOR_STD = None
sim_key = "k2"
PRIOR_SIM = max(prior_res, key=lambda x: J(x[2][sim_key]))[0]["prior"]
if J(max(prior_res, key=lambda x: J(x[2][sim_key]))[2][sim_key]) <= J(base_sim[sim_key]) + 0.0015:
    PRIOR_SIM = None
aux["s2.selected_std"] = 0 if PRIOR_STD is None else 1
aux["s2.selected_sim"] = 0 if PRIOR_SIM is None else 1
if PRIOR_SIM:
    aux["s2.sim_choice.lam"], aux["s2.sim_choice.C"] = PRIOR_SIM["lam"], PRIOR_SIM["C"]
    aux["s2.sim_choice.where"] = WHERE.index(PRIOR_SIM["where"])
t = tick("s2_prior", t)

# ================================================================ S3: memory calibration (no competition first)
A_GRID = (0.25, 0.5, 1.0) if args.quick else (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
Q_GRID = (0.8, 0.9) if args.quick else (0.5, 0.8, 0.9, 0.95)
MODES = ("3v2", "full", "mix")
seen_lo = {mo: mem_variant(mode=mo)["val"][("seen", "tune")] for mo in MODES}
rank047 = float((seen_lo["3v2"] < B047).mean())
aux["s3.b047_rank_in_tune_seen"] = rank047
# log-odds distribution shift: tune seen (training-like) vs real holdout vs test competitors
lo_test = mem_variant(need_test=True)["test"]["holdout"][1]
for nm, arr in (("tune_seen", seen_lo["3v2"]), ("hold_real", mem_variant()["val"][("real", "holdout")]),
                ("hold_unseen", mem_variant()["val"][("unseen", "holdout")]), ("test", lo_test)):
    for q in (0.5, 0.9, 0.99):
        aux[f"s3.logodds.{nm}.q{int(q * 100)}"] = float(np.quantile(arr, q)) if len(arr) else 0.0
    aux[f"s3.logodds.{nm}.mean"] = float(arr.mean()) if len(arr) else 0.0


def recalls_nocomp(s, cfg):
    return recalls(s, dict(cfg, post=NONE), n=0)


mem_res = []
for mo in MODES:
    for a in A_GRID:
        for bm in ("fixed", "test_quantile"):
            for q in (Q_GRID + (rank047,)):
                b = float(np.quantile(seen_lo[mo], q))
                mc = {"model": "hgb", "a": a, "b": b, "mode": mo}
                if bm == "test_quantile":
                    mc.update(b_mode="test_quantile", b_rank=q)
                mem_res.append((mc, recalls_nocomp("tune", {"memory": mc})))
base_nomem = recalls_nocomp("tune", {})
mem047_nocomp = recalls_nocomp("tune", {"memory": M047})
aux["s3.tune.nomem.J"], aux["s3.tune.mem047.J"] = J(base_nomem), J(mem047_nocomp)
for mo in MODES:
    for bm in ("fixed", "test_quantile"):
        cand = [x for x in mem_res if x[0]["mode"] == mo and x[0].get("b_mode", "fixed") == bm]
        bmc, br = max(cand, key=lambda x: J(x[1]))
        tag = f"s3.best.{mo}.{bm}"
        aux[f"{tag}.J"], aux[f"{tag}.real"], aux[f"{tag}.seen"], aux[f"{tag}.a"] = J(br), br["real"], br["seen"], bmc["a"]
# top 3 memory calibrations (no competition) -> with 047's BP and full competition
top_mem = sorted(mem_res, key=lambda x: -J(x[1]))[:3]
mem_comp = [(M047, r047["tune"])]
for mc, _ in top_mem:
    mem_comp.append((mc, recalls("tune", {"memory": mc, "post": P047})))
for i, (mc, r) in enumerate(mem_comp[1:]):
    aux[f"s3.comp.{i}.J"], aux[f"s3.comp.{i}.seen"], aux[f"s3.comp.{i}.a"] = J(r), r["seen"], mc["a"]
    aux[f"s3.comp.{i}.mode"] = MODES.index(mc["mode"])
    aux[f"s3.comp.{i}.qmode"] = 1 if mc.get("b_mode") else 0
ok = [x for x in mem_comp if better(x[1], r047["tune"])]
MEM_CAL = max(ok, key=lambda x: J(x[1]))[0]
if J(max(ok, key=lambda x: J(x[1]))[1]) <= J(r047["tune"]) + 0.0015:
    MEM_CAL = M047
aux["s3.selected_changed"] = int(MEM_CAL is not M047)
t = tick("s3_memory_calibration", t)

# ================================================================ S4: extra memory features
GROUP_SETS = [()] + [(g,) for g in pc.GROUPS] + [tuple(pc.GROUPS)]
feat_res = []
for gs in GROUP_SETS:
    mv = mem_variant(groups=gs)
    lo = mv["val"][("seen", "tune")]
    b = float(np.quantile(lo, rank047))
    mc = {"model": "hgb", "a": M047["a"], "b": b, "groups": list(gs)}
    r = recalls_nocomp("tune", {"memory": mc})
    tag = "s4." + ("base" if not gs else "+".join(gs) if len(gs) == 1 else "all")
    aux[f"{tag}.pair_auc"], aux[f"{tag}.probe_auc"] = mv["auc"], mv.get("probe", -1.0)
    aux[f"{tag}.tune_nocomp.J"], aux[f"{tag}.tune_nocomp.real"], aux[f"{tag}.tune_nocomp.seen"] = J(r), r["real"], r["seen"]
    feat_res.append((gs, mc, r, mv))
# leave-one-out from "all"
if not args.quick:
    for g0 in pc.GROUPS:
        gs = tuple(x for x in pc.GROUPS if x != g0)
        mv = mem_variant(groups=gs)
        aux[f"s4.all_minus.{g0}.pair_auc"] = mv["auc"]
# a feature set is a candidate only if it helps without the review-count shortcut (probe <= base + 0.05)
base_probe = feat_res[0][3].get("probe", 0.5)
cand = [x for x in feat_res[1:] if x[3].get("probe", 0.5) <= base_probe + 0.05 and J(x[2]) > J(feat_res[0][2]) + 0.0015]
MEM_FEAT = None
if cand:
    gs, mc, _, _ = max(cand, key=lambda x: J(x[2]))
    r = recalls("tune", {"memory": mc, "post": P047})
    aux["s4.selected.comp.J"], aux["s4.selected.comp.seen"] = J(r), r["seen"]
    if better(r, r047["tune"]) and J(r) > J(r047["tune"]) + 0.0015:
        MEM_FEAT = mc
aux["s4.selected"] = 0 if MEM_FEAT is None else 1 + GROUP_SETS.index(tuple(MEM_FEAT["groups"]))
t = tick("s4_features", t)

# ================================================================ S5: BP recalibration (staged)
def bp_stage(mem_cfg, prior=None, label="s5"):
    base_cfg = {"memory": mem_cfg}
    if prior:
        base_cfg["prior"] = prior
    BETAS = (0.25, 0.5, 0.75, 1.0)
    res = []
    for T in ((1.0, 2.0) if args.quick else (0.75, 1.0, 1.5, 2.0, 2.5)):
        post = {"method": "bp", "K": 50, "T": T, "iters": 16, "damping": 0.5, "eps": 0.0, "null": None, "betas": BETAS}
        for beta, r in zip(BETAS, recalls_multi("tune", base_cfg, [post])):
            res.append((dict(post, beta=beta, betas=None), r))
    ok = [x for x in res if better(x[1], r047["tune"])] or res
    best = max(ok, key=lambda x: J(x[1]))[0]
    for K in ((30,) if args.quick else (30, 75)):
        post = dict(best, K=K, betas=(best["beta"],))
        res.append((dict(best, K=K), recalls_multi("tune", base_cfg, [post])[0]))
    best_post = max([x for x in res if better(x[1], r047["tune"])] or res, key=lambda x: J(x[1]))
    post = dict(best_post[0], standardize=False, betas=(best_post[0]["beta"],))
    r = recalls_multi("tune", base_cfg, [post])[0]
    aux[f"{label}.nostd.J"] = J(r)
    res.append((dict(best_post[0], standardize=False), r))
    best_post = max([x for x in res if better(x[1], r047["tune"])] or res, key=lambda x: J(x[1]))
    for key in ("K", "T", "beta"):
        aux[f"{label}.best.{key}"] = best_post[0][key]
    aux[f"{label}.best.standardize"] = int(best_post[0].get("standardize", True))
    aux[f"{label}.best.J"], aux[f"{label}.best.seen"] = J(best_post[1]), best_post[1]["seen"]
    for T in sorted({pc_["T"] for pc_, _ in res}):
        aux[f"{label}.byT.{T}"] = max(J(r) for pc_, r in res if pc_["T"] == T)
    post = {k: v for k, v in best_post[0].items() if k != "betas"}
    return post, best_post[1]


POST_RECAL, r_recal = bp_stage(M047)
if J(r_recal) <= J(r047["tune"]) + 0.0015:
    POST_RECAL = P047
t = tick("s5_bp", t)

# ================================================================ S6: combination, holdout for the selected
mem_choice = MEM_FEAT or MEM_CAL
combo_post, r_combo = bp_stage(mem_choice, PRIOR_STD, "s6.bp")
CANDS = {"047": C047}
if MEM_CAL is not M047:
    CANDS["memcal"] = {"memory": MEM_CAL, "post": P047}
if MEM_FEAT:
    CANDS["memfeat"] = {"memory": MEM_FEAT, "post": P047}
if POST_RECAL is not P047:
    CANDS["bprecal"] = {"memory": M047, "post": POST_RECAL}
if PRIOR_STD:
    CANDS["prior"] = dict(C047, prior=PRIOR_STD)
combo = {"memory": mem_choice, "post": combo_post}
if PRIOR_STD:
    combo["prior"] = PRIOR_STD
CANDS["combo"] = combo
tune_r = {nm: (r047["tune"] if nm == "047" else recalls("tune", c)) for nm, c in CANDS.items()}
for nm, r in tune_r.items():
    aux[f"s6.tune.{nm}.J"], aux[f"s6.tune.{nm}.Jp"] = J(r), Jp(r)
SEL = max(tune_r, key=lambda nm: (J(tune_r[nm]) if better(tune_r[nm], r047["tune"]) else -1))
if J(tune_r[SEL]) <= J(r047["tune"]) + 0.0015:
    SEL = "047"
aux["s6.selected"] = list(CANDS).index(SEL)
t = tick("s6_tune", t)

# holdout: 047, the selection, and the hypothesis-dependent prior on top of the selection
hold_cfgs = {"047": C047, "sel": CANDS[SEL]}
if PRIOR_SIM:
    hold_cfgs["sel+prior_sim"] = dict(CANDS[SEL], prior=PRIOR_SIM)
HOLD = {}
for nm, cfg in hold_cfgs.items():
    HOLD[nm] = {k: run(k, "holdout", cfg) for k in KINDS}
    r = {k: float((HOLD[nm][k][0] <= 10).mean()) for k in KINDS}
    for k in KINDS:
        aux[f"hd.{nm}.{k}"] = r[k]
        for depth in (20, 50):
            aux[f"hd.{nm}.{k}.r{depth}"] = float((HOLD[nm][k][0] <= depth).mean())
    aux[f"hd.{nm}.J"], aux[f"hd.{nm}.Jp"] = J(r), Jp(r)
    if PRIOR_SIM:
        rs = recalls("holdout", cfg, rows=SIMS[sim_key]["holdout"])
        aux[f"hd.{nm}.sim.{sim_key}.J"], aux[f"hd.{nm}.sim.{sim_key}.seen"] = J(rs), rs["seen"]
for nm in hold_cfgs:
    if nm == "047":
        continue
    for k in KINDS:
        ranks, top = HOLD[nm][k]
        b_ranks, b_top = HOLD["047"][k]
        kn = known_for(k, "holdout")
        w_, l_, p_ = paired(ranks <= 10, b_ranks <= 10)
        pre = f"cmp.{nm}.{k}"
        aux[f"{pre}.wins"], aux[f"{pre}.losses"], aux[f"{pre}.p"] = w_, l_, p_
        aux[f"{pre}.top10_changed"] = changed(top, b_top)
        aux[f"{pre}.top10_known_delta"] = float(kn[top].mean() - kn[b_top].mean())
        aux[f"{pre}.top1_known_delta"] = float(kn[top[:, 0]].mean() - kn[b_top[:, 0]].mean())
        aux[f"{pre}.recovered_11_30"] = int(((b_ranks > 10) & (b_ranks <= 30) & (ranks <= 10)).sum())
        aux[f"{pre}.lost_top10"] = int(((b_ranks <= 10) & (ranks > 10)).sum())
        gb = bucket_of(gold["holdout"])
        for lo, hi in BUCKETS:
            sel = (gb > lo) & (gb <= hi)
            if sel.any():
                aux[f"{pre}.delta_by_n_c.{lo}_{hi}"] = float((ranks[sel] <= 10).mean() - (b_ranks[sel] <= 10).mean())
# paired bootstrap of the J difference (selection vs 047), queries resampled within each part
if SEL != "047":
    rng = np.random.default_rng(0)
    diffs = []
    hr = {k: (HOLD["sel"][k][0] <= 10).astype(float) - (HOLD["047"][k][0] <= 10).astype(float) for k in KINDS}
    for _ in range(2000):
        dd = {k: hr[k][rng.integers(0, len(hr[k]), len(hr[k]))].mean() for k in KINDS}
        diffs.append(0.54 * dd["real"] + 0.46 * dd["seen"])
    diffs = np.array(diffs)
    aux["boot.sel_vs_047.J_mean"], aux["boot.sel_vs_047.p_le_0"] = float(diffs.mean()), float((diffs <= 0).mean())
    aux["boot.sel_vs_047.ci_lo"], aux["boot.sel_vs_047.ci_hi"] = float(np.quantile(diffs, 0.05)), float(np.quantile(diffs, 0.95))
t = tick("s6_holdout", t)

# ================================================================ S7: blend with 047 (rank level, tune)
if SEL != "047":
    tops = {}
    for k in KINDS:
        tops[k] = (run(k, "tune", C047)[1], run(k, "tune", CANDS[SEL])[1], val[(k, "tune")][2])
    for w in (0.25, 0.5, 0.75):
        r = {}
        for k in KINDS:
            ta, tb, g = tops[k]
            hit = []
            for i in range(len(g)):
                sc = {}
                for lst, ww in ((ta[i], 1 - w), (tb[i], w)):
                    for pos, it in enumerate(lst):
                        sc[int(it)] = sc.get(int(it), 0.0) + ww / (60.0 + pos + 1)
                hit.append(int(g[i]) in sorted(sc, key=lambda x: -sc[x])[:10])
            r[k] = float(np.mean(hit))
        aux[f"s7.blend.w{w}.tune.J"] = J(r)
t = tick("s7_blend", t)

# ================================================================ outputs: configs and test CSVs
cfg_dir = OUT / "configs"
cfg_dir.mkdir(exist_ok=True)


def to_file_cfg(cfg):
    out = {}
    if cfg.get("memory"):
        out["memory"] = cfg["memory"]
    if cfg.get("prior"):
        out["prior"] = cfg["prior"]
    out["post"] = cfg.get("post", NONE)
    return out


written = {}
cands = {"047_check": C047, "selected": CANDS[SEL]}
if PRIOR_SIM:
    cands["selected+prior_sim"] = dict(CANDS[SEL], prior=PRIOR_SIM)
    cands["047+prior_sim"] = dict(C047, prior=PRIOR_SIM)
for nm, cfg in cands.items():
    fc = to_file_cfg(cfg)
    (cfg_dir / f"{nm}.json").write_text(json.dumps(fc, indent=1))
    S = pc.test_scores5(d, meta, gold, cat_of, fc)
    top = top_items(T_items, S)
    path = OUT / f"test_{nm}.csv"
    joint.save_csv(path, test_qids, item_ids, top)
    written[nm] = top
    aux[f"test.{nm}.top1_known"] = float(known_all[top[:, 0]].mean())
    aux[f"test.{nm}.top10_known"] = float(known_all[top].mean())
# 047 identity: this code with 047's config against joint.py, and against the submitted CSV
ref = top_items(T_items, joint.test_scores(d, {k: [m[:, :4] for m in v] for k, v in meta.items()}, gold, CFG047))
aux["check.047_same_as_joint"] = int(np.array_equal(ref, written["047_check"]))
if args.ref047:
    aux["check.047_csv_identical"] = int(filecmp.cmp(OUT / "test_047_check.csv", args.ref047, shallow=False))
for nm, top in written.items():
    if nm != "047_check":
        aux[f"test.{nm}.top10_changed_vs_047"] = changed(top, written["047_check"])
        aux[f"test.{nm}.top1_changed_vs_047"] = float((top[:, 0] != written["047_check"][:, 0]).mean())
t = tick("outputs", t)

aux["timing"] = timing
aux["total_s"] = round(time.time() - T0, 1)
(OUT / "aux.json").write_text(json.dumps(aux, indent=1, allow_nan=False))
print(f"done: {len(aux)} numbers in {aux['total_s']} s; selected {SEL}; prior_sim {'yes' if PRIOR_SIM else 'no'}")
