#!/usr/bin/env python3
"""Semantic CF (SemCF) and CF baselines for FMRec, scored on the frozen candidate protocol.

SemCF = LightGCN whose item ego embeddings are text embeddings of the item (title / tags / category /
description), FROZEN, while user ego embeddings start random and are learned with BPR through the usual
LightGCN propagation. After training the users live in the semantic space of the items.

Methods (--methods, comma separated):
  lgcn_file  score with an existing LightGCN embeddings file (--lgcn_json; the file FMRec retrieves
             neighbours with, e.g. results/lightgcn_books/lightgcn_embeddings.json). No training.
  cf_repo    scripts/train_lightgcn.py defaults (dim 64, 2 layers, 100 full-batch epochs, lr 1e-3), last epoch.
  cf         LightGCN, random learnable users and items, mini-batch BPR, epoch chosen on validation NDCG@5.
  semcf      semantic CF as above (no projection: the LightGCN dimension is the encoder dimension).
  text       no training: user = mean text embedding of its training items, score = cosine.

Score (--score, default cos): dot(user, L2-normalised final item vector). With layer-mean LightGCN an item
outside the training graph keeps only layer 0, so its final vector is ~1/(L+1) as long as a graph item and
a raw dot product pushes cold items down.

Two data formats:
  * master / MemRec format: --data_path <x>.inter (+ <x>.meta), --eval_user_list, --candidate_file
    (frozen 1 target + 9 negatives, same file as llmrank_fmrec_history.py). Validation candidates: the
    validation item + the same number of negatives drawn from items outside the user's train/val/test,
    seeded per user.
  * Amazon-2018 domains of the paper (release-ecir2027 data): --json_dir data/<Domain> with items.json,
    user_sequences_10.json, user_negatives_10.json, selected_user_ids.json. 20 candidates, same order as the
    release engine (sha256 deterministic shuffle, salt "<split>_candidates").
Graph = training interactions only. Metrics = Hit/NDCG@{1,3,5,10,20} and MRR, single target, ties keep the
candidate order (same definition as metrics() in llmrank_fmrec_history.py).
"""

import argparse
import hashlib
import html
import json
import math
import os
import random
import re
import sys
import time
from typing import Dict, List, Optional

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

KS = (1, 3, 5, 10, 20)
REPORT = ["Hit@1", "Hit@3", "Hit@5", "NDCG@3", "NDCG@5", "Hit@10", "NDCG@10", "MRR"]
AMAZON = {"software": "Software_1000u", "prime_pantry": "Prime_Pantry_1000u", "video_games": "Video_Game"}


def deterministic_shuffle(values, salt=""):
    """Same as fmrec.common.deterministic_shuffle on release-ecir2027 (candidate order of the paper runs)."""
    values = list(values)
    material = salt + "||" + "||".join(str(v) for v in values)
    rng = random.Random(int(hashlib.sha256(material.encode("utf-8")).hexdigest()[:16], 16))
    rng.shuffle(values)
    return values


def _clean(x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    if isinstance(x, (list, tuple)):
        x = " ".join(str(v) for v in x)
    x = html.unescape(re.sub(r"<[^>]+>", " ", str(x)))
    x = re.sub(r"\s+", " ", x).strip()
    return "" if x.lower() in ("nan", "none", "n/a") else x


def compose_text(title, cat, body, max_chars: int) -> str:
    parts = [_clean(title) or "Unknown item"]
    if _clean(cat):
        parts.append(f"Category: {_clean(cat)}.")
    if _clean(body):
        parts.append(_clean(body)[:max_chars])
    return " ".join(parts)


# ----------------------------------------------------------------------------------------------- data
class Domain:
    """Common view of a dataset: users/items indexed 0..n-1, train edges, candidates, item texts."""

    def _finish(self, train: Dict, item_ids: List, user_ids: List):
        self.item_ids, self.user_ids = item_ids, user_ids
        self.iidx = {i: k for k, i in enumerate(item_ids)}
        self.uidx = {u: k for k, u in enumerate(user_ids)}
        eu, ei = [], []
        self.train_pos: Dict[int, set] = {}
        for u in user_ids:
            pos = {self.iidx[i] for i in train.get(u, []) if i in self.iidx}
            self.train_pos[self.uidx[u]] = pos
            for i in pos:
                eu.append(self.uidx[u])
                ei.append(i)
        self.edge_users = np.asarray(eu, dtype=np.int64)
        self.edge_items = np.asarray(ei, dtype=np.int64)
        self.item_degree = np.bincount(self.edge_items, minlength=len(item_ids))
        self.n_users, self.n_items = len(user_ids), len(item_ids)

    @classmethod
    def from_json_dir(cls, data_dir: str, max_chars: int):
        d = cls()
        d.name = os.path.basename(os.path.normpath(data_dir))
        load = lambda f: json.load(open(os.path.join(data_dir, f), encoding="utf-8"))
        meta, seqs, negs = load("items.json"), load("user_sequences_10.json"), load("user_negatives_10.json")
        sel = os.path.join(data_dir, "selected_user_ids.json")
        d.eval_users = [str(u) for u in load("selected_user_ids.json")] if os.path.exists(sel) else list(seqs)
        d._cands = {}
        for u in d.eval_users:
            for split in ("val", "test"):
                gt = [str(x) for x in seqs[u].get(split, [])]
                neg = [str(x) for x in negs[u].get(f"{split}_neg", [])]
                d._cands[(u, split)] = (deterministic_shuffle(gt + neg, salt=f"{split}_candidates"), gt)
        item_ids = sorted(meta)
        d.texts = [compose_text(meta[i].get("title"), meta[i].get("main_cat") or meta[i].get("category"),
                                " ".join(_clean(meta[i].get(k)) for k in ("description", "feature")), max_chars)
                   for i in item_ids]
        d._finish({u: s.get("train", []) for u, s in seqs.items()}, item_ids, list(seqs))
        d.protocol = "Amazon json: test + 19 test_neg, deterministic_shuffle salt test_candidates"
        return d

    @classmethod
    def from_inter(cls, data_path: str, eval_user_list: Optional[str], candidate_file: Optional[str],
                   max_chars: int, seed: int):
        import pandas as pd
        from src.data import RecDataset
        d = cls()
        d.name = os.path.splitext(os.path.basename(data_path))[0]
        ds = RecDataset(data_path, seed=seed)
        users = sorted(int(u) for u in ds.test_data)
        if eval_user_list:
            obj = json.load(open(eval_user_list, encoding="utf-8"))
            ids = obj.get("user_ids") if isinstance(obj, dict) else obj
            users = [int(u) for u in ids if int(u) in ds.test_data]
        d.eval_users = users
        if not candidate_file or not os.path.exists(candidate_file):
            raise FileNotFoundError("--candidate_file (frozen candidates of llmrank_fmrec_history.py) is required")
        raw = json.load(open(candidate_file, encoding="utf-8"))
        raw = raw.get("users", raw)
        d._cands = {}
        for u in users:
            row = raw[str(u)]
            if int(row["target"]) != int(ds.test_data[u]):
                raise ValueError(f"target mismatch for user {u}")
            cands = [int(x) for x in row["candidates"]]
            d._cands[(u, "test")] = (cands, [int(row["target"])])
            # validation: val item + same number of negatives outside the user's items, seeded per user
            rng = random.Random(seed * 1000003 + u)
            seen = set(ds.get_user_all_items(u))
            neg = []
            while len(neg) < len(cands) - 1:
                x = rng.randrange(ds.n_items)
                if x not in seen and x not in neg:
                    neg.append(x)
            vc = [int(ds.valid_data[u])] + neg
            rng.shuffle(vc)
            d._cands[(u, "val")] = (vc, [int(ds.valid_data[u])])
        # item text from <x>.meta (all text columns, not only the ones RecDataset keeps)
        meta_path = os.path.splitext(data_path)[0] + ".meta"
        texts = {}
        if os.path.exists(meta_path):
            mdf = pd.read_csv(meta_path, sep="\t")
            cols = {c.lower(): c for c in mdf.columns}
            tcol = cols.get("title")
            ccol = cols.get("tags") or cols.get("categories") or cols.get("category") or cols.get("main_cat")
            dcol = cols.get("description")
            for r in mdf.itertuples(index=False):
                r = r._asdict() if hasattr(r, "_asdict") else dict(zip(mdf.columns, r))
                texts[int(r[cols["item_id"]])] = compose_text(r.get(tcol) if tcol else "", r.get(ccol) if ccol else "",
                                                             r.get(dcol) if dcol else "", max_chars)
        else:
            print(f"warning: {meta_path} not found, semcf/text will see only item ids")
        item_ids = list(range(int(ds.n_items)))
        d.texts = [texts.get(i, f"Item {i}") for i in item_ids]
        d._finish({u: ds.train_data.get(u, []) for u in range(int(ds.n_users))}, item_ids, list(range(int(ds.n_users))))
        d.protocol = f"frozen candidates {candidate_file}"
        return d

    def candidates(self, user, split):
        return self._cands[(user, split)]


def rank_metrics(pos: int) -> Dict[str, float]:
    m = {}
    for k in KS:
        m[f"Hit@{k}"] = 1.0 if pos < k else 0.0
        m[f"NDCG@{k}"] = 1.0 / math.log2(pos + 2) if pos < k else 0.0
    m["MRR"] = 1.0 / (pos + 1)
    return m


def evaluate(dom: Domain, score_fn, split: str, per_user: bool = False):
    """score_fn(user_id, [item_id]) -> scores. Mean metrics, plus a split by whether the target is in the graph."""
    rows, groups = [], {"cold": [], "warm": []}
    for u in dom.eval_users:
        cands, gt = dom.candidates(u, split)
        scores = np.asarray(score_fn(u, cands), dtype=np.float64)
        order = np.argsort(-scores, kind="stable")  # ties keep the candidate order
        ranked = [cands[k] for k in order]
        pos = min(ranked.index(g) for g in gt)
        m = rank_metrics(pos)
        rows.append(m)
        cold = all(dom.item_degree[dom.iidx[g]] == 0 for g in gt if g in dom.iidx)
        groups["cold" if cold else "warm"].append(m)
        if per_user:
            m.update(user_id=u, ranked=ranked, ground_truth=gt, target_cold=cold)

    def mean(rs):
        return {k: float(np.mean([r[k] for r in rs])) for k in REPORT} if rs else {}

    out = mean(rows)
    out["n_users"] = len(rows)
    out["cold"] = dict(mean(groups["cold"]), n_users=len(groups["cold"]))
    out["warm"] = dict(mean(groups["warm"]), n_users=len(groups["warm"]))
    return (out, rows) if per_user else out


# ------------------------------------------------------------------------------------------ text emb
def encode_items(dom: Domain, encoder: str, cache_dir: str, batch: int, pooling: str, max_len: int) -> np.ndarray:
    """L2-normalised text embeddings, rows in dom.item_ids order. Cached as .npy."""
    texts = dom.texts
    key = hashlib.sha1((encoder + pooling + str(max_len) + "\n".join(texts)).encode("utf-8")).hexdigest()[:10]
    os.makedirs(cache_dir, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9]+", "_", encoder).strip("_")[-40:]
    path = os.path.join(cache_dir, f"{dom.name}_{slug}_{key}.npy")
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
                    msk = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                    v = (h * msk).sum(1) / msk.sum(1).clamp_min(1.0)
                outs.append(v.float().cpu().numpy())
        emb = np.concatenate(outs, 0)
    emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
    emb = emb.astype(np.float32)
    np.save(path, emb)
    print(f"[text] encoded {len(texts)} items with {encoder} -> dim {emb.shape[1]} in {time.time() - t0:.0f}s ({path})")
    return emb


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
        return evaluate(dom, lambda uid, c: itf[[dom.iidx[x] for x in c]] @ uf[dom.uidx[uid]], "val")["NDCG@5"]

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
    info = {"best_val_NDCG@5": best[0], "best_epoch": best[1], "dim": int(dim), "layers": layers, "lr": lr,
            "reg": reg, "train_seconds": round(time.time() - t0, 1)}
    return best[2][0], best[2][1], info


def save_embeddings(path, dom, uf, itf, meta):
    """Same JSON layout as train_lightgcn.py (users / items / meta, L2-normalised)."""
    un = uf / np.clip(np.linalg.norm(uf, axis=1, keepdims=True), 1e-12, None)
    inn = itf / np.clip(np.linalg.norm(itf, axis=1, keepdims=True), 1e-12, None)
    payload = {"users": {str(u): un[k].round(6).tolist() for k, u in enumerate(dom.user_ids)},
               "items": {str(i): inn[k].round(6).tolist() for k, i in enumerate(dom.item_ids)}, "meta": meta}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)


# ------------------------------------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("data (one of --data_path / --json_dir / --domain)")
    g.add_argument("--data_path", default=None, help="MemRec .inter file (master), e.g. "
                   "data/processed/instructrec-books/instructrec-books.inter")
    g.add_argument("--eval_user_list", default=None)
    g.add_argument("--candidate_file", default=None, help="frozen candidates, e.g. results/books_candidates_1k_memrec_test.json")
    g.add_argument("--data_seed", type=int, default=42, help="RecDataset seed / validation negatives (.inter only)")
    g.add_argument("--json_dir", default=None, help="Amazon domain dir (items.json, user_sequences_10.json, ...)")
    g.add_argument("--domain", default=None, choices=sorted(AMAZON), help="shortcut for --json_dir data/<Domain>")
    p.add_argument("--out_dir", default=None, help="default results/semantic_cf/<dataset>")
    p.add_argument("--methods", default="cf_repo,cf,semcf,text")
    p.add_argument("--lgcn_json", default=None, help="existing embeddings for method lgcn_file")
    p.add_argument("--seeds", default="2027", help="comma separated, e.g. 2027,2028,2029 (mean is reported)")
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
    p.add_argument("--save_embeddings", action="store_true",
                   help="write <method>_s<seed>.emb.json (text: text.emb.json) in the train_lightgcn.py layout, usable as FMRec --lightgcn_embeddings for neighbour retrieval")
    args = p.parse_args()

    if args.domain and not args.json_dir:
        args.json_dir = os.path.join(REPO, "data", AMAZON[args.domain])
    if args.data_path:
        dom = Domain.from_inter(args.data_path, args.eval_user_list, args.candidate_file, args.max_desc_chars,
                                args.data_seed)
    elif args.json_dir:
        dom = Domain.from_json_dir(args.json_dir, args.max_desc_chars)
    else:
        p.error("give --data_path (master .inter) or --json_dir / --domain (Amazon)")
    out_dir = args.out_dir or os.path.join(REPO, "results", "semantic_cf", args.domain or dom.name)
    os.makedirs(out_dir, exist_ok=True)
    cold_test = sum(all(dom.item_degree[dom.iidx[g]] == 0 for g in dom.candidates(u, "test")[1]) for u in dom.eval_users)
    n_cand = len(dom.candidates(dom.eval_users[0], "test")[0])
    print(f"{dom.name}: users={dom.n_users} items={dom.n_items} train_edges={len(dom.edge_users)} "
          f"items_in_graph={(dom.item_degree > 0).sum()} eval_users={len(dom.eval_users)} candidates={n_cand} "
          f"cold_test_targets={cold_test}")

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",")]
    text_emb = None
    if any(m in ("semcf", "text") for m in methods):
        text_emb = encode_items(dom, args.encoder, os.path.join(REPO, "results", "semantic_cf", "emb_cache"),
                                args.encode_batch, args.pooling, args.max_len)

    summary = {"dataset": dom.name, "n_eval_users": len(dom.eval_users), "n_candidates": n_cand,
               "cold_test_targets": int(cold_test), "encoder": args.encoder if text_emb is not None else None,
               "protocol": dom.protocol, "args": vars(args), "methods": {}}

    def dot_scorer(uf, itf):
        return lambda uid, c: itf[[dom.iidx[x] for x in c]] @ uf[dom.uidx[uid]]

    for m in methods:
        runs = []
        if m == "lgcn_file":
            if not args.lgcn_json or not os.path.exists(args.lgcn_json):
                print(f"skip lgcn_file: --lgcn_json missing ({args.lgcn_json})")
                continue
            with open(args.lgcn_json, encoding="utf-8") as f:
                pl = json.load(f)
            U, I = pl.get("users", {}), pl.get("items", {})
            dim = len(next(iter(U.values())))
            zero = np.zeros(dim, dtype=np.float32)
            miss_i = sum(1 for i in dom.item_ids if str(i) not in I)
            miss_u = sum(1 for u in dom.eval_users if str(u) not in U)

            def sc(uid, c, U=U, I=I, zero=zero):
                uvec = np.asarray(U.get(str(uid), zero), dtype=np.float32)
                return np.asarray([np.dot(uvec, np.asarray(I.get(str(x), zero), dtype=np.float32)) for x in c])
            res = evaluate(dom, sc, "test")
            res["info"] = {"file": args.lgcn_json, "meta": pl.get("meta"), "missing_items": miss_i,
                           "missing_users": miss_u, "val_NDCG@5": evaluate(dom, sc, "val")["NDCG@5"]}
            runs.append(res)
        elif m == "text":
            itn = text_emb
            ufs = np.zeros((dom.n_users, itn.shape[1]), dtype=np.float32)
            for uu, pos in dom.train_pos.items():
                if pos:
                    ufs[uu] = itn[list(pos)].mean(0)
            res = evaluate(dom, dot_scorer(ufs, itn), "test")
            res["info"] = {"val_NDCG@5": evaluate(dom, dot_scorer(ufs, itn), "val")["NDCG@5"]}
            runs.append(res)
            if args.save_embeddings:
                save_embeddings(os.path.join(out_dir, "text.emb.json"), dom, ufs, itn,
                                dict(method="text", encoder=args.encoder))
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
        for part in ("cold", "warm"):
            agg[part] = {k: float(np.mean([r[part][k] for r in runs])) for k in REPORT if k in runs[0][part]}
            agg[part]["n_users"] = runs[0][part]["n_users"]
        agg["runs"] = runs
        summary["methods"][m] = agg
        print(f"-> {m}: " + " ".join(f"{k}={agg[k]:.4f}" for k in REPORT[:5]), flush=True)
        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print("\nmethod      " + " ".join(f"{k:>8s}" for k in REPORT[:5]) + "   N@5 cold / warm")
    for m, a in summary["methods"].items():
        print(f"{m:11s} " + " ".join(f"{a[k]:8.4f}" for k in REPORT[:5])
              + f"   {a['cold'].get('NDCG@5', float('nan')):.4f} / {a['warm'].get('NDCG@5', float('nan')):.4f}")
    print(f"\nsummary: {os.path.join(out_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
