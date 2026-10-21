#!/usr/bin/env python3
"""LightGCN pretraining for FMRec collaborative retrieval (training interactions only).

The graph is built from each user's TRAINING items; validation and test items never enter it
(they only appear in the item vocabulary). The output file is read by the retrieval step:
    {"users": {user_id: [...]}, "items": {item_id: [...]}, "meta": {...}}
Embeddings are the L2-normalised mean of the layer-0..L propagated embeddings.
"""

import argparse
import json
import os
import random
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_train_graph(data_dir: str):
    """Users, item vocabulary and TRAIN edges from the prepared domain directory."""
    with open(os.path.join(data_dir, "items.json"), "r", encoding="utf-8") as f:
        item_ids = sorted(json.load(f).keys())
    with open(os.path.join(data_dir, "user_sequences_10.json"), "r", encoding="utf-8") as f:
        sequences = json.load(f)

    user_ids = list(sequences.keys())
    item_index = {iid: idx for idx, iid in enumerate(item_ids)}
    users, items = [], []
    train_pos: Dict[int, Set[int]] = {}
    for uidx, uid in enumerate(user_ids):
        positives = {item_index[i] for i in sequences[uid].get("train", []) if i in item_index}
        train_pos[uidx] = positives
        for iidx in positives:
            users.append(uidx)
            items.append(iidx)

    if not users:
        raise ValueError(f"No training edges found in {data_dir}")

    return (
        user_ids,
        item_ids,
        np.asarray(users, dtype=np.int64),
        np.asarray(items, dtype=np.int64),
        train_pos,
    )


def build_normalized_adj(
    n_users: int,
    n_items: int,
    users: np.ndarray,
    items: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """D^{-1/2} A D^{-1/2} on the user-item bipartite graph."""
    u = torch.from_numpy(users).long()
    i = torch.from_numpy(items).long() + n_users

    row = torch.cat([u, i])
    col = torch.cat([i, u])
    n_nodes = n_users + n_items

    degree = torch.bincount(row, minlength=n_nodes).float()
    inv_sqrt = degree.clamp_min(1.0).pow(-0.5)
    values = inv_sqrt[row] * inv_sqrt[col]

    adj = torch.sparse_coo_tensor(
        torch.stack([row, col]), values,
        size=(n_nodes, n_nodes), dtype=torch.float32,
    ).coalesce()

    return adj.to(device)


def sample_negatives(
    edge_users: np.ndarray,
    train_pos: Dict[int, Set[int]],
    n_items: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """One negative per positive edge; exclude TRAIN positives only."""
    negatives = np.empty(len(edge_users), dtype=np.int64)
    user_to_indices: Dict[int, List[int]] = {}

    for idx, uid in enumerate(edge_users):
        user_to_indices.setdefault(int(uid), []).append(idx)

    for uid, indices in user_to_indices.items():
        positives = train_pos[uid]
        if len(positives) >= n_items:
            raise ValueError(f"User {uid} has no available negative item")

        sampled = []
        while len(sampled) < len(indices):
            need = len(indices) - len(sampled)
            draws = rng.integers(0, n_items, size=max(16, need * 2))
            for iid in draws:
                iid = int(iid)
                if iid not in positives:
                    sampled.append(iid)
                    if len(sampled) == len(indices):
                        break

        negatives[np.asarray(indices)] = np.asarray(sampled, dtype=np.int64)

    return negatives


class LightGCN(nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int, n_layers: int):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.n_layers = n_layers

        self.user_embedding = nn.Embedding(n_users, dim)
        self.item_embedding = nn.Embedding(n_items, dim)

        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)

    def propagate(self, adj: torch.Tensor):
        x = torch.cat(
            [self.user_embedding.weight, self.item_embedding.weight], dim=0
        )
        layers = [x]

        for _ in range(self.n_layers):
            x = torch.sparse.mm(adj, x)
            layers.append(x)

        final = torch.stack(layers, dim=0).mean(dim=0)
        return final[:self.n_users], final[self.n_users:]


def train(args) -> None:
    seed_all(args.seed)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    user_ids, item_ids, edge_users, edge_items, train_pos = load_train_graph(args.data_dir)

    n_users, n_items = len(user_ids), len(item_ids)
    print(
        f"Device={device}; users={n_users}; items={n_items}; "
        f"train_edges={len(edge_users)}"
    )

    adj = build_normalized_adj(
        n_users, n_items, edge_users, edge_items, device
    )

    model = LightGCN(
        n_users, n_items, args.embedding_dim, args.n_layers
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    users_t = torch.from_numpy(edge_users).long().to(device)
    pos_items_t = torch.from_numpy(edge_items).long().to(device)
    rng = np.random.default_rng(args.seed)

    pbar = tqdm(range(1, args.epochs + 1), desc="Train LightGCN")

    for _epoch in pbar:
        model.train()
        optimizer.zero_grad()

        neg_items = sample_negatives(
            edge_users, train_pos, n_items, rng
        )
        neg_items_t = torch.from_numpy(neg_items).long().to(device)

        user_emb, item_emb = model.propagate(adj)
        u = user_emb[users_t]
        pos = item_emb[pos_items_t]
        neg = item_emb[neg_items_t]

        pos_score = (u * pos).sum(dim=1)
        neg_score = (u * neg).sum(dim=1)
        bpr = F.softplus(neg_score - pos_score).mean()

        ego_u = model.user_embedding(users_t)
        ego_pos = model.item_embedding(pos_items_t)
        ego_neg = model.item_embedding(neg_items_t)
        reg = (
            ego_u.pow(2).sum(dim=1)
            + ego_pos.pow(2).sum(dim=1)
            + ego_neg.pow(2).sum(dim=1)
        ).mean()

        loss = bpr + args.reg * reg
        loss.backward()
        optimizer.step()

        pbar.set_postfix(
            loss=f"{loss.item():.4f}", bpr=f"{bpr.item():.4f}"
        )

    model.eval()
    with torch.no_grad():
        user_emb, item_emb = model.propagate(adj)
        user_emb = F.normalize(user_emb, p=2, dim=1).cpu()
        item_emb = F.normalize(item_emb, p=2, dim=1).cpu()

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    payload = {
        "users": {uid: user_emb[idx].tolist() for idx, uid in enumerate(user_ids)},
        "items": {iid: item_emb[idx].tolist() for idx, iid in enumerate(item_ids)},
        "meta": {
            "method": "LightGCN",
            "graph_split": "train_only",
            "negative_exclusion": "train_positives_only",
            "embedding_dim": args.embedding_dim,
            "n_layers": args.n_layers,
            "epochs": args.epochs,
            "lr": args.lr,
            "reg": args.reg,
            "seed": args.seed,
            "final_embedding": "mean(layer_0,...,layer_L)",
            "l2_normalized": True,
        },
    }

    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    if args.checkpoint_path:
        os.makedirs(os.path.dirname(args.checkpoint_path) or ".", exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "meta": payload["meta"],
            },
            args.checkpoint_path,
        )

    print(f"Saved embeddings: {args.output_path}")
    if args.checkpoint_path:
        print(f"Saved checkpoint: {args.checkpoint_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data/Software_1000u",
                   help="Prepared domain directory (items.json, user_sequences_10.json, ...).")
    p.add_argument("--output_path", default="results/software/lightgcn_s2027.json")
    p.add_argument("--checkpoint_path", default=None)
    p.add_argument("--embedding_dim", type=int, default=64)
    p.add_argument("--n_layers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--reg", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--device", default=None)

    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
