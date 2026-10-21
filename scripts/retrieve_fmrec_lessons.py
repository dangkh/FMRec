#!/usr/bin/env python3
"""
Retrieve FMRec failure lessons with pretrained LightGCN user embeddings.

For each evaluation user u (paper Eq. 5-7):
    1) find the top-K similar OTHER users N_u by LightGCN cosine similarity;
    2) the candidate failure pool is ALL lessons of u plus ALL lessons of N_u.
The LLM selector in llmrank_fmrec_history.py then keeps at most L lessons.

Source variants (Fig. 3):
    --neighbor_mode lightgcn --include_self      FMRec
    --top_k_neighbors 0      --include_self      Personal Only
    --neighbor_mode random   --include_self      Personal and Random User
    --neighbor_mode random   --no-include_self   Random User

Inputs:
    --lightgcn_embeddings
        JSON from train_lightgcn.py:
        {
          "users": {"0": [...], ...},
          "items": {...},
          "meta": {...}
        }

    --failure_memory
        JSONL from build_fmrec_lessons.py.
        Each row contains at least:
          source_user_id, lesson, confidence, memory_id

    --eval_user_list
        Same evaluation user list used by llmrank.py.

Outputs:
    retrieved_lessons_by_user.jsonl
        Directly consumable by llmrank.py --lessons_file
        Example:
        {
          "user_id": 12,
          "memory_facts": [...],          # flat lesson texts
          "candidate_pool": [             # read by the selector
            {"source_type": "personal" | "collaborative",
             "source_user_id", "similarity", "memory_id", "lesson", ...}
          ]
        }

    retrieval_audit.jsonl
        Full source/similarity/memory trace.

    summary.json
        Retrieval coverage statistics.

No LLM call is made here.
No LightGCN training is performed here.
No test interaction is used here.
"""

import argparse
import hashlib
import json
import os
import random
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np
from tqdm import tqdm


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------

def load_eval_users(path: str, max_users: Optional[int] = None) -> List[int]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    ids = obj.get("user_ids") if isinstance(obj, dict) else obj
    if ids is None:
        raise ValueError(f"No user_ids found in {path}")

    users = [int(x) for x in ids]

    if max_users is not None and max_users > 0:
        users = users[:max_users]

    return users


def load_user_embeddings(path: str) -> Dict[int, np.ndarray]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    raw_users = payload.get("users", {})
    if not raw_users:
        raise ValueError(f"No user embeddings found in {path}")

    out: Dict[int, np.ndarray] = {}

    for uid, vec in raw_users.items():
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))

        if norm <= 1e-12:
            continue

        # Normalize again for robustness, even if train_lightgcn.py already did.
        out[int(uid)] = arr / norm

    print(f"✓ Loaded LightGCN embeddings for {len(out)} users")
    return out


def load_failure_memory(path: str) -> Dict[int, List[Dict[str, Any]]]:
    by_user: Dict[int, List[Dict[str, Any]]] = defaultdict(list)

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            row = json.loads(line)

            source_uid = int(row["source_user_id"])
            lesson = str(row.get("lesson", "") or "").strip()

            # Retrieval uses only generalized lessons.
            if not lesson or lesson.upper() == "NONE":
                continue

            row["source_user_id"] = source_uid
            row["lesson"] = lesson
            row["confidence"] = float(row.get("confidence", 0.0) or 0.0)

            by_user[source_uid].append(row)

    # Deterministic ordering: strongest lesson first.
    for uid in by_user:
        by_user[uid].sort(
            key=lambda x: (
                -float(x.get("confidence", 0.0)),
                str(x.get("memory_id", "")),
            )
        )

    n_lessons = sum(len(v) for v in by_user.values())
    print(
        f"✓ Loaded {n_lessons} usable lessons "
        f"from {len(by_user)} source users"
    )

    return dict(by_user)


def append_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Lesson selection
# ---------------------------------------------------------------------------

def all_lessons_for_user(
    source_uid: int,
    lessons_by_user: Dict[int, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    return list(lessons_by_user.get(source_uid, []))


def retrieve_random_users(
    query_uid: int,
    lessons_by_user: Dict[int, List[Dict[str, Any]]],
    top_k: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """K random OTHER users with lessons (seeded per query user); similarity is not used."""
    pool = sorted(u for u, rows in lessons_by_user.items() if u != query_uid and rows)
    digest = hashlib.sha256(f"random_users::{seed}::{query_uid}".encode("utf-8")).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    picked = rng.sample(pool, min(top_k, len(pool)))
    return [{"source_user_id": u, "similarity": 0.0} for u in picked]


def retrieve_neighbor_users(
    query_uid: int,
    embeddings: Dict[int, np.ndarray],
    lessons_by_user: Dict[int, List[Dict[str, Any]]],
    top_k: int,
) -> List[Dict[str, Any]]:
    """
    Retrieve top-K OTHER users by LightGCN cosine similarity.

    Only users with at least one usable generalized lesson are eligible,
    because users without memory cannot contribute to FMRec retrieval.
    """
    query_vec = embeddings.get(query_uid)
    if query_vec is None:
        return []

    candidates = []

    for source_uid, source_lessons in lessons_by_user.items():
        if source_uid == query_uid or not source_lessons:
            continue

        source_vec = embeddings.get(source_uid)
        if source_vec is None:
            continue

        cosine = float(np.dot(query_vec, source_vec))

        candidates.append({
            "source_user_id": source_uid,
            "similarity": cosine,
        })

    candidates.sort(
        key=lambda x: (
            -x["similarity"],
            x["source_user_id"],
        )
    )

    return candidates[:top_k]


def _pool_row(memory: Dict[str, Any], source_type: str, source_uid: int, similarity: float) -> Dict[str, Any]:
    return {
        "source_type": source_type,
        "source_user_id": source_uid,
        "similarity": similarity,
        "memory_id": memory.get("memory_id", ""),
        "confidence": float(memory.get("confidence", 0.0)),
        "lesson": memory["lesson"],
        "correct_item_id": memory.get("correct_item_id"),
        "correct_item_title": memory.get("correct_item_title", ""),
        "wrong_item_id": memory.get("wrong_item_id"),
        "wrong_item_title": memory.get("wrong_item_title", ""),
    }


def retrieve_for_user(
    uid: int,
    embeddings: Dict[int, np.ndarray],
    lessons_by_user: Dict[int, List[Dict[str, Any]]],
    top_k_neighbors: int,
    include_self: bool,
    label_sources: bool,
    neighbor_mode: str = "lightgcn",
    seed: int = 2027,
    max_pool_size: int = 20,
) -> Dict[str, Any]:
    selected: List[Dict[str, Any]] = []

    # 1) All of the target user's own lessons (M_u).
    if include_self:
        for own in all_lessons_for_user(uid, lessons_by_user):
            selected.append(_pool_row(own, "personal", uid, 1.0))

    # 2) All lessons of the top-K similar (or random) other users.
    if top_k_neighbors <= 0:
        neighbors = []
    elif neighbor_mode == "random":
        neighbors = retrieve_random_users(uid, lessons_by_user, top_k_neighbors, seed)
    else:
        neighbors = retrieve_neighbor_users(
            query_uid=uid,
            embeddings=embeddings,
            lessons_by_user=lessons_by_user,
            top_k=top_k_neighbors,
        )

    for neighbor in neighbors:
        source_uid = int(neighbor["source_user_id"])
        for memory in all_lessons_for_user(source_uid, lessons_by_user):
            selected.append(_pool_row(memory, "collaborative", source_uid, float(neighbor["similarity"])))

    # Cap the pool (as in the experiments): highest-confidence lessons first.
    if max_pool_size > 0 and len(selected) > max_pool_size:
        selected = sorted(selected, key=lambda r: (-r["confidence"], str(r["memory_id"])))[:max_pool_size]

    memory_facts = []

    for row in selected:
        lesson = row["lesson"]

        if label_sources:
            if row["source_type"] == "personal":
                lesson = f"Personal failure lesson: {lesson}"
            else:
                lesson = f"Collaborative failure lesson: {lesson}"

        memory_facts.append(lesson)

    return {
        "user_id": uid,
        "memory_facts": memory_facts,
        "selected": selected,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args) -> None:
    users = load_eval_users(args.eval_user_list, args.max_users)
    embeddings = load_user_embeddings(args.lightgcn_embeddings)
    lessons_by_user = load_failure_memory(args.failure_memory)

    os.makedirs(args.output_dir, exist_ok=True)

    lessons_path = os.path.join(
        args.output_dir,
        "retrieved_lessons_by_user.jsonl",
    )
    audit_path = os.path.join(
        args.output_dir,
        "retrieval_audit.jsonl",
    )
    summary_path = os.path.join(
        args.output_dir,
        "summary.json",
    )

    for path in (lessons_path, audit_path):
        if os.path.exists(path):
            os.remove(path)

    n_with_self = 0
    n_with_collab = 0
    n_with_any = 0
    total_collab = 0
    total_lessons = 0
    missing_embedding = 0

    pbar = tqdm(users, desc="Retrieve FMRec lessons")

    for uid in pbar:
        result = retrieve_for_user(
            uid=uid,
            embeddings=embeddings,
            lessons_by_user=lessons_by_user,
            top_k_neighbors=args.top_k_neighbors,
            include_self=args.include_self,
            label_sources=args.label_sources,
            neighbor_mode=args.neighbor_mode,
            seed=args.seed,
            max_pool_size=args.max_pool_size,
        )

        selected = result["selected"]
        personal = [
            x for x in selected
            if x["source_type"] == "personal"
        ]
        collaborative = [
            x for x in selected
            if x["source_type"] == "collaborative"
        ]

        if uid not in embeddings:
            missing_embedding += 1

        if personal:
            n_with_self += 1

        if collaborative:
            n_with_collab += 1

        if selected:
            n_with_any += 1

        total_collab += len(collaborative)
        total_lessons += len(selected)

        append_jsonl(
            lessons_path,
            [{
                "user_id": uid,
                "memory_facts": result["memory_facts"],
                "candidate_pool": selected,
            }],
        )

        append_jsonl(
            audit_path,
            [{
                "user_id": uid,
                "n_personal": len(personal),
                "n_collaborative": len(collaborative),
                "selected_lessons": selected,
            }],
        )

        pbar.set_postfix({
            "self": n_with_self,
            "collab": n_with_collab,
        })

    n = len(users)

    summary = {
        "method": "FMRec LightGCN lesson retrieval",
        "n_eval_users": n,
        "lightgcn_embeddings": args.lightgcn_embeddings,
        "failure_memory": args.failure_memory,
        "top_k_neighbors": args.top_k_neighbors,
        "neighbor_mode": args.neighbor_mode,
        "include_self": args.include_self,
        "label_sources": args.label_sources,
        "seed": args.seed,
        "max_pool_size": args.max_pool_size,
        "users_with_personal_lesson": n_with_self,
        "personal_coverage": n_with_self / n if n else 0.0,
        "users_with_collaborative_lesson": n_with_collab,
        "collaborative_coverage": n_with_collab / n if n else 0.0,
        "users_with_any_lesson": n_with_any,
        "memory_coverage": n_with_any / n if n else 0.0,
        "avg_collaborative_lessons": total_collab / n if n else 0.0,
        "avg_pool_size": total_lessons / n if n else 0.0,
        "users_missing_lightgcn_embedding": missing_embedding,
        "outputs": {
            "llmrank_lessons": lessons_path,
            "retrieval_audit": audit_path,
        },
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print("FMRec retrieval complete")
    print("=" * 80)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    print("\nNext step:")
    print(
        f"python scripts/llmrank_fmrec_history.py "
        f"--lessons_file {lessons_path} --selector llm"
    )


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--lightgcn_embeddings",
        default="results/lightgcn_software_s2027/lightgcn_embeddings.json",
    )
    p.add_argument(
        "--failure_memory",
        default="results/fmrec_lessons_software_s2027/failure_memory.jsonl",
    )
    p.add_argument(
        "--eval_user_list",
        default="data/eval_user_samples/eval_user_sample_1k_software.json",
    )
    p.add_argument(
        "--output_dir",
        default="results/pool_software_s2027",
    )

    p.add_argument("--top_k_neighbors", type=int, default=4)
    p.add_argument(
        "--neighbor_mode",
        choices=["lightgcn", "random"],
        default="lightgcn",
        help="lightgcn = top-K by cosine similarity; random = K random other users (Fig. 3 controls).",
    )
    p.add_argument("--seed", type=int, default=2027, help="Seed of --neighbor_mode random.")
    p.add_argument("--max_pool_size", type=int, default=20, help="Upper bound on the candidate failure pool (0 = no cap).")
    p.add_argument(
        "--include_self",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument(
        "--label_sources",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Prefix facts with Personal/Collaborative so the final LLM "
            "knows which evidence is direct vs transferred."
        ),
    )
    p.add_argument("--max_users", type=int, default=None)

    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
