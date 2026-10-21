#!/usr/bin/env python3
"""
Convert a sampled Amazon-2018 domain into the RecDataset format used by FMRec.

Input (--runtime_dir), one directory per domain:
    items.json              {asin: {"title", "main_cat", "description", ...}}
    user_sequences_10.json  {user: {"train": [...], "val": [asin], "test": [asin]}}
    user_negatives_10.json  {user: {"val_neg": [...], "test_neg": [...]}}  (19 each)
    selected_user_ids.json  [user, ...]  (the 1,000 sampled users)

Output:
    data/processed/<name>/<name>.inter   user_id  item_id  timestamp   (TSV)
    data/processed/<name>/<name>.meta    item_id  asin  title  category  description
    data/processed/<name>/<name>.idmap.json
    data/eval_user_samples/eval_user_sample_1k_<name>.json
    results/<name>_candidates_1k_test.json

The .inter timestamps preserve each user's chronological order (train..., val, test),
so RecDataset's leave-one-out split reproduces the original train/validation/test split.
The candidate file freezes the 20 test candidates (target + 19 negatives) in the same
order used by every method in the paper.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import re
import html
from typing import Any, Dict, List


def deterministic_shuffle(values: List[Any], salt: str = "") -> List[Any]:
    """Seeded shuffle that depends only on the values and the salt."""
    values = list(values)
    seed_material = salt + "||" + "||".join(str(v) for v in values)
    seed = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:16], 16)
    random.Random(seed).shuffle(values)
    return values


def clean(value: Any) -> str:
    if isinstance(value, list):
        value = " ".join(str(x) for x in value)
    text = html.unescape(re.sub(r"<[^>]+>", " ", str(value or "")))
    return re.sub(r"\s+", " ", text).strip()


def category(info: Dict[str, Any]) -> str:
    raw = info.get("main_cat") or info.get("category") or info.get("categories") or ""
    if isinstance(raw, list):
        raw = " > ".join(str(x) for x in raw)
    raw = str(raw)
    alt = re.search(r'alt=["\']([^"\']+)["\']', raw, flags=re.IGNORECASE)
    if alt:
        raw = alt.group(1)
    return clean(raw).strip(" /|>") or "Unknown"


def main(args) -> None:
    rd = args.runtime_dir
    items = json.load(open(os.path.join(rd, "items.json"), encoding="utf-8"))
    sequences = json.load(open(os.path.join(rd, "user_sequences_10.json"), encoding="utf-8"))
    negatives = json.load(open(os.path.join(rd, "user_negatives_10.json"), encoding="utf-8"))
    users = json.load(open(os.path.join(rd, "selected_user_ids.json"), encoding="utf-8"))
    users = [u for u in users if u in sequences]

    asin_to_id = {asin: idx for idx, asin in enumerate(sorted(items))}
    user_to_id = {u: idx for idx, u in enumerate(users)}

    out_dir = os.path.join(args.output_root, args.name)
    os.makedirs(out_dir, exist_ok=True)
    inter_path = os.path.join(out_dir, f"{args.name}.inter")
    with open(inter_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["user_id", "item_id", "timestamp"])
        for u in users:
            seq = sequences[u]
            ordered = list(seq["train"]) + list(seq["val"]) + list(seq["test"])
            for t, asin in enumerate(ordered):
                w.writerow([user_to_id[u], asin_to_id[asin], t])

    meta_path = os.path.join(out_dir, f"{args.name}.meta")
    with open(meta_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["item_id", "asin", "title", "category", "description"])
        for asin, iid in sorted(asin_to_id.items(), key=lambda kv: kv[1]):
            info = items.get(asin) or {}
            w.writerow([iid, asin, clean(info.get("title")) or f"Item {asin}", category(info),
                        clean(info.get("description"))[:500]])

    json.dump({"users": user_to_id, "items": asin_to_id},
              open(os.path.join(out_dir, f"{args.name}.idmap.json"), "w"), indent=1)

    os.makedirs(args.eval_user_root, exist_ok=True)
    eval_path = os.path.join(args.eval_user_root, f"eval_user_sample_1k_{args.name}.json")
    json.dump({"user_ids": [user_to_id[u] for u in users]}, open(eval_path, "w"), indent=1)

    cand_rows = {}
    for u in users:
        target = sequences[u]["test"][0]
        negs = list(negatives[u]["test_neg"])[: args.n_candidates - 1]
        ordered = deterministic_shuffle([str(target)] + [str(x) for x in negs], salt="test_candidates")
        cand_rows[str(user_to_id[u])] = {
            "target": asin_to_id[target],
            "candidates": [asin_to_id[a] for a in ordered],
        }
    os.makedirs(os.path.dirname(args.candidate_file) or ".", exist_ok=True)
    json.dump({"candidate_source": "memrec_test", "seed": None, "n_candidates": args.n_candidates,
               "users": cand_rows}, open(args.candidate_file, "w"), indent=1)

    print(json.dumps({
        "name": args.name, "users": len(users), "items": len(asin_to_id),
        "inter": inter_path, "meta": meta_path, "eval_users": eval_path, "candidates": args.candidate_file,
    }, indent=2))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--runtime_dir", required=True)
    p.add_argument("--name", required=True, help="e.g. software, video_games, prime_pantry")
    p.add_argument("--output_root", default="data/processed")
    p.add_argument("--eval_user_root", default="data/eval_user_samples")
    p.add_argument("--candidate_file", default=None)
    p.add_argument("--n_candidates", type=int, default=20)
    args = p.parse_args()
    if args.candidate_file is None:
        args.candidate_file = f"results/{args.name}_candidates_1k_test.json"
    return args


if __name__ == "__main__":
    main(parse_args())
