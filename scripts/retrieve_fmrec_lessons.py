#!/usr/bin/env python3
"""
Candidate failure pool of FMRec (paper Section 3.3, Eq. 5-7), written out for inspection.

For each evaluation user u:
    1) N_u = the K other users closest to u by cosine similarity of their LightGCN embeddings;
    2) the pool is ALL lessons of u plus ALL lessons of N_u (at most --pool_size lessons).

Source variants (Fig. 3):
    --scope dense_lgcn_fmrec_pool                    FMRec (similar users)
    --scope dense_lgcn_fmrec_pool --top_k_neighbors 0   Personal Only
    --scope dense_lgcn_fmrec_pool_random             Personal and Random User
    --scope dense_lgcn_fmrec_pool_random_noself      Random User

Outputs (in --output_dir):
    retrieved_pools.jsonl   per user: the pool with the source user and similarity of every lesson
    summary.json            coverage and pool-size statistics

llmrank_fmrec_history.py performs this same retrieval internally (same arguments) before the
selector runs; this script only makes the pools visible. No LLM call and no test label is used.
"""

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tqdm import tqdm  # noqa: E402

from fmrec.common import deterministic_shuffle  # noqa: E402
from fmrec.data_metrics import load_data  # noqa: E402
from fmrec.memory_build import load_v2_memory  # noqa: E402

DOMAINS = {"video_games": "Video_Game", "software": "Software_1000u", "prime_pantry": "Prime_Pantry_1000u"}


def main(args) -> None:
    dataset = DOMAINS[args.domain]
    data_dir = os.path.join(args.data_root, dataset)
    items_meta, sequences, negatives = load_data(
        os.path.join(data_dir, "items.json"),
        os.path.join(data_dir, "user_sequences_10.json"),
        os.path.join(data_dir, "user_negatives_10.json"),
    )
    memory_file = args.memory_file or f"results/{args.domain}/memory_s{args.seed}/memory.json"
    embeddings = args.lightgcn_embeddings or f"results/{args.domain}/lightgcn_s{args.seed}.json"

    graph, _ = load_v2_memory(memory_file, sequences, build_clusters=False)
    graph.load_lightgcn_embeddings(embeddings)

    users = list(sequences.keys())[:args.number_of_users]
    if args.max_users:
        users = users[:args.max_users]

    os.makedirs(args.output_dir, exist_ok=True)
    pool_sizes, personal_counts, users_with_collab, users_with_any = [], [], 0, 0
    with open(os.path.join(args.output_dir, "retrieved_pools.jsonl"), "w", encoding="utf-8") as out:
        for uid in tqdm(users, desc="Retrieve pools"):
            data, neg = sequences[uid], negatives[uid]
            ground_truth = [str(x) for x in data.get("test", [])]
            candidates = deterministic_shuffle(
                ground_truth + [str(x) for x in neg.get("test_neg", [])][:19], salt="test_candidates"
            )
            history = [str(x) for x in data.get("train", [])][-args.max_history_items:]
            retrieved = graph.retrieve(
                user_id=str(uid),
                recent_history_ids=history,
                candidate_ids=candidates,
                current_context_text="",
                top_k=max(3, args.pool_size),
                fmrec_top_k_neighbors=args.top_k_neighbors,
                retrieval_scope=args.scope,
                shuffle_salt=f"test:{uid}:{','.join(candidates)}",
            )
            pool = [
                {
                    "memory_id": r.lesson.memory_id,
                    "source_user_id": r.lesson.source_user_id,
                    "source": "personal" if "same_user" in r.sources else "collaborative",
                    "similarity": r.score,
                    "lesson": r.lesson.lesson,
                    "correct_item_title": r.lesson.correct_item_title,
                    "wrong_item_title": r.lesson.wrong_item_title,
                }
                for r in retrieved
            ]
            personal = sum(p["source"] == "personal" for p in pool)
            pool_sizes.append(len(pool))
            personal_counts.append(personal)
            users_with_collab += len(pool) > personal
            users_with_any += bool(pool)
            out.write(json.dumps({"user_id": uid, "pool": pool}, ensure_ascii=False) + "\n")

    n = max(1, len(users))
    summary = {
        "domain": args.domain, "scope": args.scope, "top_k_neighbors": args.top_k_neighbors,
        "n_users": len(users), "memory_file": memory_file, "lightgcn_embeddings": embeddings,
        "avg_pool_size": sum(pool_sizes) / n,
        "users_with_personal_lesson": sum(c > 0 for c in personal_counts) / n,
        "users_with_collaborative_lesson": users_with_collab / n,
        "users_with_any_lesson": users_with_any / n,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", default="software", choices=sorted(DOMAINS))
    p.add_argument("--data_root", default="data")
    p.add_argument("--memory_file", default=None)
    p.add_argument("--lightgcn_embeddings", default=None)
    p.add_argument("--output_dir", default=None)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--scope", default="dense_lgcn_fmrec_pool",
                   choices=["dense_lgcn_fmrec_pool", "dense_lgcn_fmrec_pool_random", "dense_lgcn_fmrec_pool_random_noself"])
    p.add_argument("--top_k_neighbors", type=int, default=4)
    p.add_argument("--pool_size", type=int, default=20)
    p.add_argument("--max_history_items", type=int, default=5)
    p.add_argument("--number_of_users", type=int, default=1000)
    p.add_argument("--max_users", type=int, default=None, help="Smoke test: only the first N users.")
    args = p.parse_args()
    if args.output_dir is None:
        args.output_dir = f"results/{args.domain}/pool_s{args.seed}"
    return args


if __name__ == "__main__":
    main(parse_args())
