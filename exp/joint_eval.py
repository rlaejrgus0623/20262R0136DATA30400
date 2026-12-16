"""Study: review-metadata memory + cross-query competition (dsm / comp / belief propagation) on the
saved final-stage scores of run SRC (--dump-final-scores). CPU only. Numbers only go to aux.json.

Validation (same conditions as exp/pp_eval.py):
- memory model: trained on tune seen proxies (3 query reviews vs 2 known reviews, gold and competitors
  alike), 5-fold out-of-fold on tune (the final stage's folds), tune model for holdout, tune+holdout
  model for test. Offset z + a (m - b) with b an absolute log-odds level (a quantile of tune seen
  log-odds, fixed once), chosen on tune J without competition.
- competition: one validation part + 0..20,000 test queries; validation rows compete with test rows
  scored by the matching validation model; chosen on tune J with the full test set (seen may not drop
  by more than 0.5 pt). Holdout only for the selected configurations.
The selected configuration's holdout predictions (full test set as competition) and test_final.csv
(joint.test_scores, the reproduce.sh path) are this run's output.
"""
import filecmp
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import joint  # noqa: E402
from ranking import gold_ranks, paired, top_items  # noqa: E402

SRC = sys.argv[1] if len(sys.argv) > 1 else "045"
out_dir = Path(os.environ["AR_OUT"])
runs = out_dir.parent
data = Path(os.environ.get("AR_DATA", "data"))
d, meta, gold, index = joint.load(runs / SRC / "out" / "final_scores.npz", data)
n_products = int(d["n_products"])
item_ids, test_qids = d["item_ids"], d["test_qids"]
T_items = d["test_items"]
KINDS, SPLITS = ("real", "seen", "unseen"), ("tune", "holdout")
FULL = len(T_items)
SIZES = (0, 2000, 5000, 10000, 15000, FULL)
perm = np.random.default_rng(42).permutation(FULL)
aux = {}
fold = np.random.default_rng(42).permutation(len(gold["tune"])) % 5
known_all = np.zeros(n_products, bool)
known_all[d["gold_all"]] = True
known_fit = np.zeros(n_products, bool)
known_fit[d["gold_fit"]] = True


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


def changed(a, b):
    return float((np.sort(a, axis=1) != np.sort(b, axis=1)).any(axis=1).mean())


def pad(a, w, fill):
    if a.shape[1] == w:
        return a
    out = np.full((len(a), w), fill, dtype=a.dtype)
    out[:, :a.shape[1]] = a
    return out


# ---------------------------------------------------------------- memory: features and models
fit_mem = joint.known_memory(meta, gold, ["fit"])
parts_q = {(k, s): joint.part_queries(meta, s, k) for k in KINDS for s in SPLITS}
parts_mem = {(k, s): joint.Memory(joint.part_memory(meta, gold, s, k, fit_mem), n_products)
             for k in KINDS for s in SPLITS}
val = {(k, s): (d[f"val_{k}_{s}_items"], d[f"val_{k}_{s}_scores"], gold[s]) for k in KINDS for s in SPLITS}

Qa, Qn = parts_q[("seen", "tune")]
X, y, g = joint.training_pairs(Qa, Qn, parts_mem[("seen", "tune")], val[("seen", "tune")][0],
                               val[("seen", "tune")][1], gold["tune"], range(len(Qn)))
aux["mem.train_pairs"], aux["mem.train_pos"] = int(len(y)), int(y.sum())
DAYS = list(range(5))
VARIANTS = {"hgb": ("hgb", None), "lr": ("lr", None), "hgb_days": ("hgb", DAYS)}
fold_models = {v: [joint.fit_memory(X[fold[g] != f], y[fold[g] != f], *VARIANTS[v]) for f in range(5)] for v in VARIANTS}
tune_models = {v: joint.fit_memory(X, y, *VARIANTS[v]) for v in VARIANTS}
from sklearn.metrics import roc_auc_score  # noqa: E402

for v in VARIANTS:
    oof = np.zeros(len(y))
    for f in range(5):
        sel = fold[g] == f
        oof[sel] = fold_models[v][f].predict_proba(X[sel])[:, 1]
    aux[f"mem.pair_auc.{v}"] = float(roc_auc_score(y, oof))

MODELS = ("hgb", "lr")
mem_m = {}       # (kind, split) -> {variant: log-odds}, and the entries
mem_e = {}
for (k, s), (items, scores, _) in val.items():
    mem = parts_mem[(k, s)]
    r, c, pm, _ = joint.memory_entries(items, scores, mem)
    Qa, Qn = parts_q[(k, s)]
    mem_e[(k, s)] = (r, c)
    out = {}
    for v in MODELS:
        if s == "tune":
            lo = np.zeros(len(r))
            for f in range(5):
                sel = fold[r] == f
                lo[sel] = joint.pair_logodds([fold_models[v][f]], Qa, Qn, mem, r[sel], pm[sel], one_memory=True)[0]
        else:
            lo = joint.pair_logodds([tune_models[v]], Qa, Qn, mem, r, pm, one_memory=True)[0]
        out[v] = lo
    mem_m[(k, s)] = out

# test rows as competitors in validation contexts (tune model, 5 known reviews, deployment-like averaging)
test_mem = joint.Memory(joint.known_memory(meta, gold, ["fit", "tune", "holdout"]), n_products)
TQa, TQn = joint.pad_meta(meta["test"])
T_raw = {"tune": d["test_folds"], "holdout": d["test_tune"]}
T_mem = {}
for s in SPLITS:
    r, c, pm, _ = joint.memory_entries(T_items, T_raw[s], test_mem)
    lo = joint.pair_logodds([tune_models[v] for v in MODELS], TQa, TQn, test_mem, r, pm, one_memory=False)
    T_mem[s] = ((r, c), dict(zip(MODELS, lo)))

# review-count probe: same holdout queries and same known competitors, 5 reviews (real) vs 3 (unseen)
for v in MODELS:
    er, ec = mem_e[("real", "holdout")]
    ur, uc = mem_e[("unseen", "holdout")]
    real_items = val[("real", "holdout")][0][er, ec]
    un_items = val[("unseen", "holdout")][0][ur, uc]
    a_keys = {(int(q), int(i)): x for q, i, x in zip(er, real_items, mem_m[("real", "holdout")][v])}
    b_keys = {(int(q), int(i)): x for q, i, x in zip(ur, un_items, mem_m[("unseen", "holdout")][v])}
    common = sorted(set(a_keys) & set(b_keys))
    if common:
        av = np.array([a_keys[c] for c in common])
        bv = np.array([b_keys[c] for c in common])
        lab = np.r_[np.ones(len(av)), np.zeros(len(bv))]
        aux[f"probe.{v}.auc_5_vs_3"] = float(roc_auc_score(lab, np.r_[av, bv]))
        aux[f"probe.{v}.std_ratio"] = float(av.std() / (bv.std() + 1e-9))
        aux[f"probe.{v}.n_pairs"] = len(common)

# ---------------------------------------------------------------- memory offset grid (tune, no competition)
A_GRID = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5)
Q_GRID = (0.5, 0.8, 0.9, 0.95)
B_ABS = {v: {q: float(np.quantile(mem_m[("seen", "tune")][v], q)) for q in Q_GRID} for v in MODELS}


def adjusted(k, s, mcfg):
    items, scores, _ = val[(k, s)]
    if not mcfg or mcfg["a"] == 0:
        return joint.memory_adjust(items, scores, ([], []), np.zeros(0), 0, 0)
    r, c = mem_e[(k, s)]
    return joint.memory_adjust(items, scores, (r, c), mem_m[(k, s)][mcfg["model"]], mcfg["a"], mcfg["b"])


def adjusted_test(s, mcfg):
    if not mcfg or mcfg["a"] == 0:
        return joint.memory_adjust(T_items, T_raw[s], ([], []), np.zeros(0), 0, 0)
    (r, c), lo = T_mem[s]
    return joint.memory_adjust(T_items, T_raw[s], (r, c), lo[mcfg["model"]], mcfg["a"], mcfg["b"])


def recall(k, s, S):
    return float((gold_ranks(val[(k, s)][0], S, val[(k, s)][2]) <= 10).mean())


base = {(k, s): adjusted(k, s, None) for k in KINDS for s in SPLITS}
for k in KINDS:
    for s in SPLITS:
        aux[f"base.{s}.{k}"] = recall(k, s, base[(k, s)])
base_tune = {k: aux[f"base.tune.{k}"] for k in KINDS}
aux["base.tune.J"], aux["base.tune.Jp"] = J(base_tune), Jp(base_tune)
mem_res = {}
for v in MODELS:
    for ai, a in enumerate(A_GRID):
        for qi, q in enumerate(Q_GRID):
            mc = {"model": v, "a": a, "b": B_ABS[v][q], "q": q}
            r = {k: recall(k, "tune", adjusted(k, "tune", mc)) for k in KINDS}
            mem_res[(v, a, q)] = (mc, r)
            if v == "hgb":
                for k in KINDS:
                    aux[f"mg.a{ai}.q{qi}.{k}"] = r[k]
best_mem = {}
for v in MODELS:
    key = max((x for x in mem_res if x[0] == v), key=lambda x: J(mem_res[x][1]))
    best_mem[v] = mem_res[key]
    aux[f"msel.{v}.a"], aux[f"msel.{v}.q"] = key[1], key[2]
    aux[f"msel.{v}.b"] = best_mem[v][0]["b"]
    aux[f"msel.{v}.tune_J"], aux[f"msel.{v}.tune_Jp"] = J(best_mem[v][1]), Jp(best_mem[v][1])
mv = max(best_mem, key=lambda v: J(best_mem[v][1]))
MEM = best_mem[mv][0] if J(best_mem[mv][1]) > aux["base.tune.J"] else None
aux["msel.final"] = {None: 0, "hgb": 1, "lr": 2}[MEM["model"] if MEM else None]

# ---------------------------------------------------------------- competition grids (tune, full test set)
CACHE = {}


def context(k, s, n, mcfg):
    key = (k, s, n, json.dumps(mcfg, sort_keys=True))
    if key not in CACHE:
        vi = val[(k, s)][0]
        vs = adjusted(k, s, mcfg)
        if n:
            rows = perm[:n]
            ta = adjusted_test(s, mcfg)
            w = max(vi.shape[1], T_items.shape[1])
            items = np.concatenate([pad(vi, w, -1), pad(T_items[rows], w, -1)])
            sc = np.concatenate([pad(vs, w, -np.inf), pad(ta[rows], w, -np.inf)])
        else:
            items, sc = vi, vs
        CACHE.clear()
        CACHE[key] = (items, sc, len(vi))
    return CACHE[key]


def run(k, s, n, mcfg, pcfg, extra=None):
    items, sc, nv = context(k, s, n, mcfg)
    if extra is not None:
        items, sc = np.concatenate([items, extra[0]]), np.concatenate([sc, extra[1]])
    if pcfg["method"] == "bp_multi":
        res = joint.bp_scores(items, sc, K=pcfg["K"], T=pcfg["T"], iters=pcfg["iters"], damping=pcfg["damping"],
                              eps=pcfg["eps"], null=pcfg["null"], betas=pcfg["betas"])
        return {key: gold_ranks(items[:nv], S[:nv], val[(k, s)][2]) for key, S in res.items()}
    S = joint.post_scores(items, sc, n_products, pcfg)
    return gold_ranks(items[:nv], S[:nv], val[(k, s)][2]), top_items(items[:nv], S[:nv])


post_res = []   # (cfg, recalls on tune full)
for tau in (0.5, 1.0, 2.0):
    for w in (0.05, 0.1, 0.2, 0.4):
        post_res.append({"method": "dsm", "tau": tau, "weight": w})
    for w in (0.25, 0.5, 1.0, 2.0):
        post_res.append({"method": "comp", "tau": tau, "weight": w})
results = []
for pc in post_res:
    r = {k: float((run(k, "tune", FULL, MEM, pc)[0] <= 10).mean()) for k in KINDS}
    results.append((pc, r))
ITERS, BETAS = (8, 16, 32), (0.25, 0.5, 1.0)
for K in (30, 50, 100):
    for Tm in (0.5, 1.0, 2.0):
        for eps in (0.0, 0.1):
            for null in (None, 0.0):
                multi = {"method": "bp_multi", "K": K, "T": Tm, "iters": ITERS, "damping": 0.5, "eps": eps,
                         "null": null, "betas": BETAS}
                per_kind = {k: run(k, "tune", FULL, MEM, multi) for k in KINDS}
                for it in ITERS:
                    for beta in BETAS:
                        pc = {"method": "bp", "K": K, "T": Tm, "iters": it, "damping": 0.5, "eps": eps,
                              "null": null, "beta": beta}
                        results.append((pc, {k: float((per_kind[k][(it, beta)] <= 10).mean()) for k in KINDS}))

mem_tune = {k: recall(k, "tune", adjusted(k, "tune", MEM)) for k in KINDS}
mem_tune_full = {k: float((run(k, "tune", FULL, MEM, {"method": "none"})[0] <= 10).mean()) for k in KINDS}
aux["mem.tune.J"], aux["mem.tune.full_J"] = J(mem_tune), J(mem_tune_full)
ok = [(pc, r) for pc, r in results if r["seen"] >= mem_tune_full["seen"] - 0.005]
fam_best = {}
for fam in ("dsm", "comp", "bp"):
    cand = [(pc, r) for pc, r in ok if pc["method"] == fam]
    if cand:
        pc, r = max(cand, key=lambda x: J(x[1]))
        fam_best[fam] = (pc, r)
        for k in KINDS:
            aux[f"psel.{fam}.{k}"] = r[k]
        aux[f"psel.{fam}.J"], aux[f"psel.{fam}.Jp"] = J(r), Jp(r)
        for key in ("tau", "weight", "K", "T", "iters", "eps", "beta"):
            if key in pc:
                aux[f"psel.{fam}.{key}"] = pc[key]
        if fam == "bp":
            aux["psel.bp.null"] = 0 if pc["null"] is None else 1
bp_all = [(pc, r) for pc, r in results if pc["method"] == "bp"]
for key, vals in (("K", (30, 50, 100)), ("T", (0.5, 1.0, 2.0)), ("iters", ITERS), ("eps", (0.0, 0.1)),
                  ("beta", BETAS), ("null", (None, 0.0))):
    for v in vals:
        js = [J(r) for pc, r in bp_all if pc[key] == v]
        aux[f"bpm.{key}.{'none' if v is None else v}"] = max(js) if js else 0.0
# damping check for the best BP configuration
if "bp" in fam_best:
    pc0 = fam_best["bp"][0]
    for dmp in (0.3, 0.7):
        pc = dict(pc0, damping=dmp)
        r = {k: float((run(k, "tune", FULL, MEM, pc)[0] <= 10).mean()) for k in KINDS}
        aux[f"bpd.{dmp}.J"] = J(r)
        if r["seen"] >= mem_tune_full["seen"] - 0.005:
            ok.append((pc, r))
            if J(r) > J(fam_best["bp"][1]):
                fam_best["bp"] = (pc, r)
                aux["psel.bp.damping"] = dmp
best_post = max(fam_best.values(), key=lambda x: J(x[1])) if fam_best else None
POST = best_post[0] if best_post and J(best_post[1]) > J(mem_tune_full) else {"method": "none"}
aux["psel.final"] = {"none": 0, "dsm": 1, "comp": 2, "bp": 3}[POST["method"]]
CFG = {"memory": ({"model": MEM["model"], "a": MEM["a"], "b": MEM["b"]} if MEM else None), "post": POST}
(out_dir / "joint_config.json").write_text(json.dumps(CFG, indent=1))

# ---------------------------------------------------------------- holdout: selected configurations
NONE = {"method": "none"}
hold = {}
for name, mcfg, pcfg in (("mem", MEM, NONE), ("post", None, POST), ("final", MEM, POST)):
    rr = {}
    for k in KINDS:
        ranks, top = run(k, "holdout", FULL, mcfg, pcfg)
        rr[k] = (ranks, top)
        aux[f"hd.{name}.{k}"] = float((ranks <= 10).mean())
    hold[name] = rr
    aux[f"hd.{name}.J"] = J({k: aux[f"hd.{name}.{k}"] for k in KINDS})
    aux[f"hd.{name}.Jp"] = Jp({k: aux[f"hd.{name}.{k}"] for k in KINDS})
for k in KINDS:
    b_ranks = gold_ranks(val[(k, "holdout")][0], base[(k, "holdout")], val[(k, "holdout")][2])
    b_top = top_items(val[(k, "holdout")][0], base[(k, "holdout")])
    ranks, top = hold["final"][k]
    kn = known_for(k, "holdout")
    w_, l_, p_ = paired(ranks <= 10, b_ranks <= 10)
    pre = f"fd.{k}"
    aux[f"{pre}.wins"], aux[f"{pre}.losses"], aux[f"{pre}.p"] = w_, l_, p_
    aux[f"{pre}.top10_changed"] = changed(top, b_top)
    aux[f"{pre}.top10_known_delta"] = float(kn[top].mean() - kn[b_top].mean())
    aux[f"{pre}.top1_known_delta"] = float(kn[top[:, 0]].mean() - kn[b_top[:, 0]].mean())
    aux[f"{pre}.recovered_11_30"] = int(((b_ranks > 10) & (b_ranks <= 30) & (ranks <= 10)).sum())
    aux[f"{pre}.lost_top10"] = int(((b_ranks <= 10) & (ranks > 10)).sum())
for s in SPLITS:
    for n in SIZES:
        for k in KINDS:
            aux[f"sw.{s}.n{n}.{k}"] = float((run(k, s, n, MEM, POST)[0] <= 10).mean())
# duplicate gold robustness: real holdout + the unseen-proxy twins of 10% / 25% of its queries
ui, _, _ = val[("unseen", "holdout")]
us = adjusted("unseen", "holdout", MEM)
for frac in (0.0, 0.1, 0.25):
    rows = np.random.default_rng(7).permutation(len(ui))[:int(frac * len(ui))]
    items, sc, nv = context("real", "holdout", FULL, MEM)
    w = items.shape[1]
    extra = (pad(ui[rows], w, -1), pad(us[rows], w, -np.inf)) if len(rows) else None
    for name, pcfg in (("none", NONE), ("final", POST)):
        aux[f"dup.{int(frac * 100)}.{name}"] = float((run("real", "holdout", FULL, MEM, pcfg, extra)[0] <= 10).mean())

# ---------------------------------------------------------------- outputs: predictions and test CSV
src_preds, preds = runs / SRC / "preds", out_dir / "preds"
preds.mkdir(parents=True, exist_ok=True)
for k in KINDS:
    q = np.load(src_preds / f"{k}.npz")["query_ids"]
    np.savez(preds / f"{k}.npz", query_ids=q, top10=item_ids[hold["final"][k][1]])
(preds / "manifest.json").write_text((src_preds / "manifest.json").read_text())
raw_top = top_items(T_items, d["test_final"])
S = joint.test_scores(d, meta, gold, CFG)
top_t = top_items(T_items, S)
joint.save_csv(out_dir / "test_final.csv", test_qids, item_ids, top_t)
aux["test.top10_changed"] = changed(top_t, raw_top)
aux["test.base.top10_known"] = float(known_all[raw_top].mean())
aux["test.base.top1_known"] = float(known_all[raw_top[:, 0]].mean())
aux["test.top10_known_delta"] = float(known_all[top_t].mean() - aux["test.base.top10_known"])
aux["test.top1_known_delta"] = float(known_all[top_t[:, 0]].mean() - aux["test.base.top1_known"])
# identity: no memory and no competition reproduces the incumbent's CSV byte for byte
zero = out_dir / "zero_check.csv"
joint.save_csv(zero, test_qids, item_ids, top_items(T_items, joint.test_scores(d, meta, gold, {"post": NONE})))
base_csv = runs / "012" / "test_final.csv"
aux["check.zero_csv_identical_012"] = int(base_csv.exists() and filecmp.cmp(zero, base_csv, shallow=False))
zero.unlink()
aux["n_numbers"] = len(aux) + 1
(out_dir / "aux.json").write_text(json.dumps(aux, allow_nan=False))
print(f"joint study done: {len(aux)} numbers; config {json.dumps(CFG)}")
