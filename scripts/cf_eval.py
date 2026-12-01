#!/usr/bin/env python3
"""CF baselines on the FMRec candidate protocol: LightGCN (CF) and semantic CF (SemCF).

Every method scores the same 20 candidates per user as FMRec (test item + 19 test negatives, order from
fmrec.common.deterministic_shuffle with salt "test_candidates", ties keep that order) and is scored with
fmrec.data_metrics.calculate_paper_ranking_metrics, so the numbers are directly comparable to summary.json
of the FMRec runs.

Methods (--methods, comma separated):
  lgcn_file  score with an existing embeddings file (--lgcn_json, e.g. the Drive *.lgcn_embeddings.json
             that FMRec uses for neighbour retrieval). No training. Score = dot(user, item).
  cf_repo    scripts/train_lightgcn.py exactly as in the repo (dim 64, 2 layers, 100 full-batch epochs,
             lr 1e-3), last epoch, no model selection.
  cf         LightGCN, user and item embeddings random and learnable, mini-batch BPR,
             epoch chosen by validation NDCG@5 (val item + 19 val negatives).
  semcf      semantic CF: item ego embeddings = text embeddings of title/category/description, FROZEN;
             user ego embeddings random and learnable; same LightGCN propagation and BPR loss as cf.
             No projection: the LightGCN dimension is the encoder dimension.
  text       no training: user = mean text embedding of its training items, score = cosine.

Score (--score, default cos): dot(user, L2-normalised final item vector). With layer-mean LightGCN an item
outside the training graph keeps only layer 0, so its final vector is ~1/(L+1) as long as a graph item;
with a raw dot product cold items are pushed down (software, SemCF N@5 0.39 dot vs 0.45 cos).

Graph = training interactions only (validation / test never enter it), as in train_lightgcn.py.
"""

import argparse
import hashlib
import html
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from fmrec.common import deterministic_shuffle  # noqa: E402
from fmrec.data_metrics import calculate_paper_ranking_metrics  # noqa: E402

DOMAINS = {"software": "Software_1000u", "prime_pantry": "Prime_Pantry_1000u", "video_games": "Video_Game"}
REPORT = ["hit@1", "hit@3", "hit@5", "ndcg@3", "ndcg@5", "hit@10", "ndcg@10", "hit@20"]


# ----------------------------------------------------------------------------------------------- data
class Domain:
    def __init__(self, data_dir: str):
        with open(os.path.join(data_dir, "items.json"), encoding="utf-8") as f:
            self.items_meta = json.load(f)
        with open(os.path.join(data_dir, "user_sequences_10.json"), encoding="utf-8") as f:
            self.sequences = json.load(f)
        with open(os.path.join(data_dir, "user_negatives_10.json"), encoding="utf-8") as f:
            self.negatives = json.load(f)
        sel_path = os.path.join(data_dir, "selected_user_ids.json")
        if os.path.exists(sel_path):
            with open(sel_path, encoding="utf-8") as f:
                self.eval_users = [str(u) for u in json.load(f)]
        else:
            self.eval_users = list(self.sequences.keys())
        # same vocabulary / user order as train_lightgcn.py
        self.item_ids = sorted(self.items_meta.keys())
        self.user_ids = list(self.sequences.keys())
        self.iidx = {i: k for k, i in enumerate(self.item_ids)}
        self.uidx = {u: k for k, u in enumerate(self.user_ids)}
        eu, ei = [], []
        self.train_pos: Dict[int, set] = {}
        for u, s in self.sequences.items():
            pos = {self.iidx[i] for i in s.get("train", []) if i in self.iidx}
            self.train_pos[self.uidx[u]] = pos
            for i in pos:
                eu.append(self.uidx[u])
                ei.append(i)
        self.edge_users = np.asarray(eu, dtype=np.int64)
        self.edge_items = np.asarray(ei, dtype=np.int64)
        self.item_degree = np.bincount(self.edge_items, minlength=len(self.item_ids))
        self.n_users, self.n_items = len(self.user_ids), len(self.item_ids)

    def candidates(self, user: str, split: str):
        s, n = self.sequences[user], self.negatives[user]
        gt = [str(x) for x in s.get(split, [])]
        neg = [str(x) for x in n.get(f"{split}_neg", [])]
        return deterministic_shuffle(gt + neg, salt=f"{split}_candidates"), gt


def evaluate(dom: Domain, score_fn, split: str, users: Optional[List[str]] = None, per_user: bool = False):
    """score_fn(user_id, [item_id]) -> np.ndarray of scores. Returns mean metrics (+ cold/warm split)."""
    users = users or dom.eval_users
    rows, groups = [], {"cold": [], "warm": []}
    for u in users:
        cands, gt = dom.candidates(u, split)
        scores = np.asarray(score_fn(u, cands), dtype=np.float64)
        order = np.argsort(-scores, kind="stable")  # ties keep the shuffled candidate order
        ranked = [cands[k] for k in order]
        m = calculate_paper_ranking_metrics(ranked, gt)
        rows.append(m)
        cold = all(dom.item_degree[dom.iidx[g]] == 0 for g in gt if g in dom.iidx)
        groups["cold" if cold else "warm"].append(m)
        if per_user:
            m["user_id"], m["ranked"], m["ground_truth"], m["test_item_cold"] = u, ranked, gt, cold

    def mean(rs):
        return {k: float(np.mean([r[k] for r in rs])) for k in REPORT} if rs else {}

    out = mean(rows)
    out["n_users"] = len(rows)
    out["cold"] = dict(mean(groups["cold"]), n_users=len(groups["cold"]))
    out["warm"] = dict(mean(groups["warm"]), n_users=len(groups["warm"]))
    return (out, rows) if per_user else out


# ------------------------------------------------------------------------------------------ text emb
def _clean(x) -> str:
    if isinstance(x, list):
        x = " ".join(str(v) for v in x)
    x = html.unescape(re.sub(r"<[^>]+>", " ", str(x or "")))
    return re.sub(r"\s+", " ", x).strip()


def item_text(info: dict, max_chars: int) -> str:
    title = _clean(info.get("title")) or "Unknown item"
    cat = _clean(info.get("main_cat") or info.get("category"))
    desc = _clean(info.get("description"))
    feat = _clean(info.get("feature"))
    parts = [title]
    if cat:
        parts.append(f"Category: {cat}.")
    body = " ".join(p for p in [desc, feat] if p)
    if body:
        parts.append(body[:max_chars])
    return " ".join(parts)


def encode_items(dom: Domain, encoder: str, cache_dir: str, tag: str, max_chars: int, batch: int,
                 pooling: str, max_len: int) -> np.ndarray:
    """L2-normalised text embeddings, rows in dom.item_ids order. Cached as .npy."""
    texts = [item_text(dom.items_meta[i], max_chars) for i in dom.item_ids]
    key = hashlib.sha1((encoder + pooling + str(max_len) + "\n".join(texts)).encode("utf-8")).hexdigest()[:10]
    os.makedirs(cache_dir, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9]+", "_", encoder).strip("_")[-40:]
    path = os.path.join(cache_dir, f"{tag}_{slug}_{key}.npy")
    if os.path.exists(path):
        print(f"[text] cache hit {path}")
        return np.load(path)
    t0 = time.time()
    if encoder == "tfidf":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        x = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words="english", max_features=50000).fit_transform(texts)
        emb = TruncatedSVD(n_components=min(256, x.shape[1] - 1), random_state=0).fit_transform(x)
    else:
        import torch
        from transformers import AutoModel, AutoTokenizer
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(encoder)
        model = AutoModel.from_pretrained(encoder).to(dev).eval()
        outs = []
        with torch.no_grad():
            for s in range(0, len(texts), batch):
                enc = tok(texts[s:s + batch], padding=True, truncation=True, max_length=max_len,
                          return_tensors="pt").to(dev)
                h = model(**enc).last_hidden_state
                if pooling == "cls":
                    v = h[:, 0]
                else:
                    m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                    v = (h * m).sum(1) / m.sum(1).clamp_min(1.0)
                outs.append(v.float().cpu().numpy())
        emb = np.concatenate(outs, 0)
    emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
    emb = emb.astype(np.float32)
    np.save(path, emb)
    print(f"[text] encoded {len(texts)} items with {encoder} -> dim {emb.shape[1]} in {time.time() - t0:.0f}s ({path})")
    return emb


# ------------------------------------------------------------------------------------------ LightGCN
def train_lightgcn(dom: Domain, args, seed: int, mode: str, text_emb: Optional[np.ndarray] = None,
                   repo_defaults: bool = False):
    """mode 'cf': both tables learnable. mode 'semcf': item table = frozen text_emb, user table learnable.
    Returns (user_final, item_final, info) as numpy arrays (not normalised)."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    nU, nI = dom.n_users, dom.n_items

    # D^-1/2 A D^-1/2 on the bipartite graph (as train_lightgcn.py)
    u = torch.from_numpy(dom.edge_users)
    i = torch.from_numpy(dom.edge_items) + nU
    row, col = torch.cat([u, i]), torch.cat([i, u])
    deg = torch.bincount(row, minlength=nU + nI).float().clamp_min(1.0).pow(-0.5)
    adj = torch.sparse_coo_tensor(torch.stack([row, col]), deg[row] * deg[col], (nU + nI, nU + nI)).coalesce().to(dev)

    if mode == "semcf":
        item_ego = torch.from_numpy(text_emb).to(dev)  # frozen (no grad)
        dim = item_ego.shape[1]
        std = args.semcf_user_std if args.semcf_user_std > 0 else 1.0 / np.sqrt(dim)
        user_ego = torch.nn.Parameter(torch.randn(nU, dim, device=dev) * std)
        params = [user_ego]
        lr, reg, layers = args.semcf_lr, args.semcf_reg, args.semcf_layers
    else:
        dim = 64 if repo_defaults else args.cf_dim
        user_ego = torch.nn.Parameter(torch.randn(nU, dim, device=dev) * 0.1)
        item_ego = torch.nn.Parameter(torch.randn(nI, dim, device=dev) * 0.1)
        params = [user_ego, item_ego]
        lr = 1e-3 if repo_defaults else args.cf_lr
        reg = 1e-4 if repo_defaults else args.cf_reg
        layers = 2 if repo_defaults else args.cf_layers

    def propagate():
        x = torch.cat([user_ego, item_ego], 0)
        acc = [x]
        for _ in range(layers):
            x = torch.sparse.mm(adj, x)
            acc.append(x)
        f = torch.stack(acc, 0).mean(0)
        return f[:nU], f[nU:]

    opt = torch.optim.Adam(params, lr=lr)
    rng = np.random.default_rng(seed)
    E = len(dom.edge_users)
    eu_t = torch.from_numpy(dom.edge_users).to(dev)
    ei_t = torch.from_numpy(dom.edge_items).to(dev)
    pos_sets = dom.train_pos

    def sample_neg(users_np):
        neg = rng.integers(0, nI, size=len(users_np))
        for k, uu in enumerate(users_np):
            while int(neg[k]) in pos_sets[int(uu)]:
                neg[k] = rng.integers(0, nI)
        return neg

    def snapshot():
        with torch.no_grad():
            uf, itf = propagate()
            if args.score == "cos":  # remove the norm gap between graph items and cold items (layers 1..L = 0)
                itf = F.normalize(itf, dim=1)
        return uf.cpu().numpy(), itf.cpu().numpy()

    def val_score(uf, itf):
        return evaluate(dom, lambda uid, c: itf[[dom.iidx[x] for x in c]] @ uf[dom.uidx[uid]], "val")["ndcg@5"]

    epochs = 100 if repo_defaults else args.epochs
    bs = E if repo_defaults else min(args.batch_size, E)
    best = (-1.0, 0, None)
    bad = 0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        perm = np.arange(E) if repo_defaults else rng.permutation(E)
        for s in range(0, E, bs):
            idx = perm[s:s + bs]
            bu = dom.edge_users[idx]
            neg = torch.from_numpy(sample_neg(bu)).to(dev)
            idx_t = torch.from_numpy(idx).to(dev)
            uu, pp = eu_t[idx_t], ei_t[idx_t]
            uf, itf = propagate()
            bpr = F.softplus((uf[uu] * itf[neg]).sum(1) - (uf[uu] * itf[pp]).sum(1)).mean()
            r = user_ego[uu].pow(2).sum(1)
            if mode != "semcf":
                r = r + item_ego[pp].pow(2).sum(1) + item_ego[neg].pow(2).sum(1)
            loss = bpr + reg * r.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if not repo_defaults and (ep % args.eval_every == 0 or ep == epochs):
            snap = snapshot()
            v = val_score(*snap)
            if v > best[0] + 1e-6:
                best, bad = (v, ep, snap), 0
            else:
                bad += 1
            print(f"  [{mode} s{seed}] ep {ep:4d} loss {loss.item():.4f} val N@5 {v:.4f} (best {best[0]:.4f} @ {best[1]})", flush=True)
            if bad >= args.patience:
                break
    if repo_defaults:
        snap = snapshot()
        best = (val_score(*snap), epochs, snap)
    info = {"best_val_ndcg@5": best[0], "best_epoch": best[1], "dim": int(dim), "layers": layers, "lr": lr,
            "reg": reg, "train_seconds": round(time.time() - t0, 1)}
    return best[2][0], best[2][1], info


def save_embeddings(path, dom, uf, itf, meta):
    un = uf / np.clip(np.linalg.norm(uf, axis=1, keepdims=True), 1e-12, None)
    inn = itf / np.clip(np.linalg.norm(itf, axis=1, keepdims=True), 1e-12, None)
    payload = {"users": {u: un[k].round(6).tolist() for k, u in enumerate(dom.user_ids)},
               "items": {i: inn[k].round(6).tolist() for k, i in enumerate(dom.item_ids)}, "meta": meta}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)


# ------------------------------------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", required=True, choices=sorted(DOMAINS))
    p.add_argument("--data_dir", default=None, help="default data/<Domain dir>")
    p.add_argument("--out_dir", default=None, help="default results/cf/<domain>")
    p.add_argument("--methods", default="cf_repo,cf,semcf,text")
    p.add_argument("--lgcn_json", default=None, help="existing embeddings for method lgcn_file")
    p.add_argument("--seeds", default="2027", help="comma separated, e.g. 2027,2028,2029")
    p.add_argument("--device", default=None)
    # training (cf, semcf)
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=2048)
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--patience", type=int, default=10, help="evaluations without val improvement")
    p.add_argument("--cf_dim", type=int, default=64)
    p.add_argument("--cf_layers", type=int, default=2)
    p.add_argument("--cf_lr", type=float, default=1e-3)
    p.add_argument("--cf_reg", type=float, default=1e-4)
    p.add_argument("--score", default="cos", choices=["dot", "cos"],
                   help="cos: L2-normalise final item vectors before scoring (val selection and test)")
    p.add_argument("--semcf_layers", type=int, default=2)
    p.add_argument("--semcf_lr", type=float, default=1e-3)
    p.add_argument("--semcf_reg", type=float, default=1e-4)
    p.add_argument("--semcf_user_std", type=float, default=0.0, help="<=0: 1/sqrt(dim)")
    # text encoder
    p.add_argument("--encoder", default="BAAI/bge-base-en-v1.5",
                   help="HF id or local path of a text encoder, or 'tfidf' (TF-IDF + SVD-256, offline)")
    p.add_argument("--pooling", default="cls", choices=["cls", "mean"], help="cls for bge, mean for e5/MiniLM")
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--max_desc_chars", type=int, default=600)
    p.add_argument("--encode_batch", type=int, default=64)
    p.add_argument("--save_embeddings", action="store_true", help="write <method>_s<seed>.emb.json (FMRec format)")
    args = p.parse_args()

    dset = DOMAINS[args.domain]
    data_dir = args.data_dir or os.path.join(REPO, "data", dset)
    out_dir = args.out_dir or os.path.join(REPO, "results", "cf", args.domain)
    os.makedirs(out_dir, exist_ok=True)
    dom = Domain(data_dir)
    cold_test = sum(all(dom.item_degree[dom.iidx[g]] == 0 for g in dom.sequences[u]["test"]) for u in dom.eval_users)
    print(f"{args.domain}: users={dom.n_users} items={dom.n_items} train_edges={len(dom.edge_users)} "
          f"items_in_graph={(dom.item_degree > 0).sum()} cold_test_items={cold_test}/{len(dom.eval_users)}")

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",")]
    text_emb = None
    if any(m in ("semcf", "text") for m in methods):
        text_emb = encode_items(dom, args.encoder, os.path.join(REPO, "results", "cf", "emb_cache"), dset,
                                args.max_desc_chars, args.encode_batch, args.pooling, args.max_len)

    summary = {"domain": args.domain, "data_dir": data_dir, "n_eval_users": len(dom.eval_users),
               "cold_test_items": int(cold_test), "encoder": args.encoder if text_emb is not None else None,
               "protocol": "20 candidates (test + 19 test_neg), deterministic_shuffle salt test_candidates",
               "args": vars(args), "methods": {}}

    def dot_scorer(uf, itf):
        return lambda uid, c: itf[[dom.iidx[x] for x in c]] @ uf[dom.uidx[uid]]

    for m in methods:
        runs = []
        if m == "lgcn_file":
            if not args.lgcn_json:
                print("skip lgcn_file: --lgcn_json not given")
                continue
            with open(args.lgcn_json, encoding="utf-8") as f:
                pl = json.load(f)
            U, I = pl.get("users", {}), pl.get("items", {})
            dim = len(next(iter(U.values())))
            zero = np.zeros(dim, dtype=np.float32)
            miss_i = sum(1 for i in dom.item_ids if i not in I)
            miss_u = sum(1 for u in dom.eval_users if u not in U)

            def sc(uid, c, U=U, I=I, zero=zero):
                uvec = np.asarray(U.get(uid, zero), dtype=np.float32)
                return np.asarray([np.dot(uvec, np.asarray(I.get(x, zero), dtype=np.float32)) for x in c])
            res = evaluate(dom, sc, "test")
            res["info"] = {"file": args.lgcn_json, "meta": pl.get("meta"), "missing_items": miss_i,
                           "missing_users": miss_u, "val_ndcg@5": evaluate(dom, sc, "val")["ndcg@5"]}
            runs.append(res)
        elif m == "text":
            itn = text_emb
            ufs = np.zeros((dom.n_users, itn.shape[1]), dtype=np.float32)
            for uu, pos in dom.train_pos.items():
                if pos:
                    ufs[uu] = itn[list(pos)].mean(0)
            res = evaluate(dom, dot_scorer(ufs, itn), "test")
            res["info"] = {"val_ndcg@5": evaluate(dom, dot_scorer(ufs, itn), "val")["ndcg@5"]}
            runs.append(res)
        elif m in ("cf", "cf_repo", "semcf"):
            for seed in seeds:
                print(f"== {m} seed {seed}")
                uf, itf, info = train_lightgcn(dom, args, seed, "semcf" if m == "semcf" else "cf", text_emb,
                                               repo_defaults=(m == "cf_repo"))
                res, rows = evaluate(dom, dot_scorer(uf, itf), "test", per_user=True)
                res["info"], res["seed"] = info, seed
                runs.append(res)
                with open(os.path.join(out_dir, f"{m}_s{seed}.per_user.jsonl"), "w", encoding="utf-8") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
                if args.save_embeddings:
                    save_embeddings(os.path.join(out_dir, f"{m}_s{seed}.emb.json"), dom, uf, itf,
                                    dict(info, method=m, seed=seed, encoder=args.encoder if m == "semcf" else None))
        else:
            print(f"unknown method {m}")
            continue
        agg = {k: float(np.mean([r[k] for r in runs])) for k in REPORT}
        agg["cold"] = {k: float(np.mean([r["cold"][k] for r in runs])) for k in REPORT if runs[0]["cold"].get(k) is not None}
        agg["warm"] = {k: float(np.mean([r["warm"][k] for r in runs])) for k in REPORT if runs[0]["warm"].get(k) is not None}
        agg["runs"] = runs
        summary["methods"][m] = agg
        print(f"-> {m}: " + " ".join(f"{k}={agg[k]:.4f}" for k in REPORT[:5]), flush=True)
        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print("\nmethod      " + " ".join(f"{k:>8s}" for k in REPORT[:5]) + "   N@5 cold / warm")
    for m, a in summary["methods"].items():
        print(f"{m:11s} " + " ".join(f"{a[k]:8.4f}" for k in REPORT[:5])
              + f"   {a['cold'].get('ndcg@5', float('nan')):.4f} / {a['warm'].get('ndcg@5', float('nan')):.4f}")
    print(f"\nsummary: {os.path.join(out_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
