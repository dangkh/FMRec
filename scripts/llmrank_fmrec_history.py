#!/usr/bin/env python3
"""
FMRec reranker (paper Sections 3.3-3.4): decision-aware lesson selection and
failure-augmented ranking.

Input per user: TRAIN history + 20 frozen test candidates + the candidate
failure pool from retrieve_fmrec_lessons.py (own lessons and lessons of
collaborative neighbors).

Stage 1, lesson selection (--selector):
    llm     the LLM selector keeps at most L lessons that apply to the user's
            history and current candidates (Eq. 8)          [FMRec]
    random  L lessons sampled uniformly from the pool      [Table 4 "without selector"]
    all     the first L lessons of the pool, no selection
Stage 2, ranking (Eq. 9): the LLM scores every candidate given the history and
the selected lessons, presented separately as the user's own lessons (R_self)
and similar users' lessons (R_nbr).

With --lessons_file omitted the script is the memory-free LLM ranker.

- Candidates are shown with C01..C20 aliases; scores are mapped back to items.
- Ties keep the frozen candidate order.
- No warm-up, no reflection, and no lesson generation occur in this script.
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
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------------------
# MemRec import
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from src.data import RecDataset
except ModuleNotFoundError as e:
    raise RuntimeError(
        f"Cannot import MemRec `src` package.\n"
        f"Place this file inside <MemRec>/scripts/.\n"
        f"Expected repository root: {REPO_ROOT}\n"
        f"Expected src directory: {REPO_ROOT / 'src'}"
    ) from e

from scripts.llm_backend import add_llm_args, make_llm


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

def clean_text(value: Any, max_chars: int = 0) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        value = " ".join(str(x) for x in value if str(x).strip())
    elif isinstance(value, dict):
        value = " ".join(str(x) for x in value.values() if str(x).strip())

    text = html.unescape(str(value))
    if text.strip().lower() in {"nan", "none"}:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if max_chars > 0 and len(text) > max_chars:
        text = text[:max_chars].rstrip() + "..."
    return text


def get_item(dataset: RecDataset, item_id: int) -> Dict[str, Any]:
    """Title + category, as shown to the ranker and the selector."""
    meta = (dataset.item_metadata or {}).get(int(item_id), {})
    return {
        "id": int(item_id),
        "title": clean_text(meta.get("title", ""), 200) or f"Item {item_id}",
        "category": clean_text(meta.get("category", ""), 100) or "Unknown",
    }


def get_history_items(dataset: RecDataset, uid: int, n_items: int) -> List[Dict[str, Any]]:
    """Last n_items TRAIN interactions, oldest to newest."""
    item_ids = dataset.get_user_train_items(uid)[-n_items:]
    return [get_item(dataset, int(item_id)) for item_id in item_ids]


# ---------------------------------------------------------------------------
# Users / candidates
# ---------------------------------------------------------------------------

def load_eval_users(
    path: Optional[str],
    dataset: RecDataset,
    max_users: Optional[int],
    seed: int,
) -> List[int]:
    """
    Match MemRec evaluation user selection.

    Priority in MemRec:
      eval_user_list > n_eval_users > all test users.

    With a fixed eval_user_list (the standard 1K setup), no RNG is consumed.
    If max_users is used without a list, MemRec reseeds Python random and
    random.sample()s the users.
    """
    if path:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)

        ids = obj.get("user_ids") if isinstance(obj, dict) else obj
        if ids is None:
            raise ValueError(f"No user_ids found in {path}")

        users = [int(x) for x in ids]
        users = [u for u in users if u in dataset.test_data]
        if max_users is not None and max_users > 0:
            users = users[:max_users]  # smoke tests; full runs use the whole list
        return users

    all_users = list(dataset.test_data.keys())

    if max_users is not None and max_users > 0 and max_users < len(all_users):
        # Exact behavior of MemRecTrainer.evaluate() when n_eval_users is used.
        random.seed(seed)
        return random.sample(all_users, max_users)

    return all_users


def make_memrec_test_candidates(
    dataset: RecDataset,
    users: List[int],
    n_candidates: int,
) -> Dict[int, Dict[str, Any]]:
    """
    Candidate construction for the FINAL test only.

    This matches MemRecTrainer.evaluate() test-candidate logic:
        target = dataset.test_data[user_id]
        all_items = set(range(dataset.n_items))
        train_history = set(dataset.get_user_train_items(user_id))
        negative_pool = all_items - train_history - {target}
        negatives = random.sample(negative_pool, n_candidates - 1)
        candidates = [target] + negatives
        random.shuffle(candidates)

    There is deliberately NO warm-up, NO reflection, and NO memory update here.
    """
    out: Dict[int, Dict[str, Any]] = {}

    for uid in users:
        target = int(dataset.test_data[uid])

        all_items = set(range(dataset.n_items))
        train_history = set(dataset.get_user_train_items(uid))
        negative_pool = list(
            all_items - train_history - {target}
        )

        if len(negative_pool) < n_candidates - 1:
            raise ValueError(
                f"User {uid}: only {len(negative_pool)} MemRec test negatives "
                f"available; need {n_candidates - 1}"
            )

        negative_items = random.sample(
            negative_pool,
            n_candidates - 1,
        )

        candidate_ids = [target] + [
            int(x) for x in negative_items
        ]
        random.shuffle(candidate_ids)

        out[uid] = {
            "target": target,
            "candidates": candidate_ids,
        }

    return out


def load_or_make_candidates(
    dataset: RecDataset,
    users: List[int],
    n_candidates: int,
    seed: int,
    path: Optional[str],
) -> Dict[int, Dict[str, Any]]:
    """
    Load a frozen candidate file, or create it once using MemRec's FINAL-test
    candidate construction.

    The generated file is then reused by Vanilla and FMRec so both methods see
    exactly the same users, target item, negatives, and candidate order.
    """
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)

        if isinstance(obj, dict) and "candidate_source" in obj:
            source = obj.get("candidate_source")
            if source != "memrec_test":
                raise ValueError(
                    f"{path} has candidate_source={source!r}. "
                    "Use a MemRec-test candidate file or delete/rename this file "
                    "so it can be regenerated."
                )
        elif isinstance(obj, dict) and "users" in obj:
            raise ValueError(
                f"{path} has no candidate_source marker. It may be an older "
                "FMRec candidate file. Delete/rename it and let this script "
                "regenerate a clean MemRec-test candidate file."
            )

        raw = obj.get("users", obj)
        out = {
            int(uid): {
                "target": int(row["target"]),
                "candidates": [int(x) for x in row["candidates"]],
            }
            for uid, row in raw.items()
        }

        for uid in users:
            if uid not in out:
                raise KeyError(f"Candidate file missing user {uid}")
            if out[uid]["target"] != int(dataset.test_data[uid]):
                raise ValueError(f"Target mismatch for user {uid}")
            if len(out[uid]["candidates"]) != n_candidates:
                raise ValueError(f"Candidate count mismatch for user {uid}")

        print(f"✓ Loaded frozen MemRec-test candidates: {path}")
        return out

    # seed_all(seed) has already seeded Python random before this function.
    out = make_memrec_test_candidates(
        dataset=dataset,
        users=users,
        n_candidates=n_candidates,
    )

    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "candidate_source": "memrec_test",
                    "seed": seed,
                    "n_candidates": n_candidates,
                    "users": {
                        str(uid): row
                        for uid, row in out.items()
                    },
                },
                f,
                indent=2,
            )
        print(f"✓ Saved frozen MemRec-test candidates: {path}")

    return out


# ---------------------------------------------------------------------------
# Failure lessons: candidate pool per user
# ---------------------------------------------------------------------------

def load_lesson_pools(path: Optional[str]) -> Dict[int, List[Dict[str, Any]]]:
    """
    Read retrieve_fmrec_lessons.py output. Each pool row keeps its source
    ("personal" or "collaborative"), memory_id and lesson text. Files without
    a candidate_pool (plain memory_facts) are treated as personal lessons.
    """
    if not path:
        return {}

    pools: Dict[int, List[Dict[str, Any]]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            uid = int(row["user_id"])
            pool = row.get("candidate_pool")
            if pool is None:
                pool = [
                    {"source_type": "personal", "memory_id": f"{uid}-{i}", "lesson": fact}
                    for i, fact in enumerate(row.get("memory_facts", []))
                ]
            seen, clean_pool = set(), []
            for item in pool:
                lesson = clean_text(item.get("lesson", ""), 600)
                memory_id = str(item.get("memory_id", ""))
                if not lesson or lesson.upper() == "NONE" or memory_id in seen:
                    continue
                seen.add(memory_id)
                clean_pool.append({**item, "lesson": lesson, "memory_id": memory_id})
            pools[uid] = clean_pool

    print(
        f"✓ Lesson pools loaded: {sum(bool(v) for v in pools.values())}/{len(pools)} users "
        f"(avg pool size {sum(len(v) for v in pools.values()) / max(1, len(pools)):.2f})"
    )
    return pools


# ---------------------------------------------------------------------------
# Stage 1: lesson selection
# ---------------------------------------------------------------------------

def build_selector_prompt(
    history_items: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    pool: List[Dict[str, Any]],
    max_lessons: int,
    min_relevance: float,
) -> str:
    history_payload = [{"title": x["title"][:160], "category": x["category"][:100]} for x in history_items]
    candidate_payload = [
        {"candidate_id": f"C{i:02d}", "title": c["title"][:180], "category": c["category"][:100]}
        for i, c in enumerate(candidates, 1)
    ]
    candidate_ids = {int(c["id"]) for c in candidates}
    memory_payload = [
        {
            "memory_id": row["memory_id"],
            "lesson": row["lesson"][:400],
            "chosen_item": clean_text(row.get("correct_item_title", ""), 160),
            "wrongly_preferred_item": clean_text(row.get("wrong_item_title", ""), 160),
            "chosen_item_is_candidate": row.get("correct_item_id") is not None and int(row["correct_item_id"]) in candidate_ids,
            "wrong_item_is_candidate": row.get("wrong_item_id") is not None and int(row["wrong_item_id"]) in candidate_ids,
        }
        for row in pool
    ]
    return f"""You are a memory applicability selector for a recommender system.

Your task is NOT to rank candidate items.
Your task is ONLY to decide which past failure lessons are applicable to the current user history and candidate set.

Select a lesson only if all conditions hold:
1. It matches concrete signals in the user's history.
2. It helps distinguish at least one current candidate from another.
3. It is specific, not a generic category match.
4. It is not only about a past wrong item unless it also points to a better current alternative.
5. Judge every lesson by the same evidence standard; its source is not a reason to prefer or reject it.

Return JSON only with this schema:
{{
  "selected": [
    {{"memory_id": "string", "relevance": 0.0, "reason": "short reason", "supported_candidate_ids": ["C01"]}}
  ]
}}

Rules:
- Select at most {max_lessons} lessons.
- Use relevance from 0.0 to 1.0.
- Only select lessons with relevance >= {min_relevance:.2f}.
- If no lesson is clearly applicable, return an empty selected list.

User recent history:
{json.dumps(history_payload, ensure_ascii=False)}

Candidate items:
{json.dumps(candidate_payload, ensure_ascii=False)}

Failure lessons:
{json.dumps(memory_payload, ensure_ascii=False)}
"""


def parse_selector(
    raw: str,
    pool: List[Dict[str, Any]],
    max_lessons: int,
    min_relevance: float,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Return (selected pool rows in selector order, valid_json)."""
    by_id = {row["memory_id"]: row for row in pool}
    try:
        selected = extract_json(raw).get("selected", [])
        valid = True
    except Exception:
        return [], False

    out, seen = [], set()
    for entry in selected if isinstance(selected, list) else []:
        if not isinstance(entry, dict):
            continue
        memory_id = str(entry.get("memory_id", "")).strip()
        if memory_id not in by_id or memory_id in seen:
            continue
        try:
            relevance = float(entry.get("relevance", 0.0))
        except Exception:
            relevance = 0.0
        if relevance < min_relevance:
            continue
        seen.add(memory_id)
        out.append(by_id[memory_id])
        if len(out) >= max_lessons:
            break
    return out, valid


def render_lesson(row: Dict[str, Any]) -> str:
    """Lesson text plus the concrete pair it was learned from (as in the factual memory)."""
    lesson = row["lesson"]
    if row.get("correct_item_title") and row.get("wrong_item_title"):
        lesson += (
            f" (Observed case: the user chose '{clean_text(row['correct_item_title'], 120)}' "
            f"while the ranker preferred '{clean_text(row['wrong_item_title'], 120)}'.)"
        )
    return lesson


def random_selection(pool: List[Dict[str, Any]], max_lessons: int, seed: int) -> List[Dict[str, Any]]:
    """Uniform choice of up to L lessons; seeded by the run seed and the pool content."""
    rows = sorted(pool, key=lambda r: r["memory_id"])
    ids = ",".join(r["memory_id"] for r in rows)
    rng = random.Random(int(hashlib.sha256(f"random_select::{seed}::{ids}".encode("utf-8")).hexdigest()[:16], 16))
    return rng.sample(rows, min(max_lessons, len(rows)))


# ---------------------------------------------------------------------------
# Stage 2: failure-augmented ranking prompt
# ---------------------------------------------------------------------------

def build_ranking_prompt(
    history_items: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    own_lessons: List[str],
    nbr_lessons: List[str],
) -> str:
    using_memory = bool(own_lessons or nbr_lessons)
    parts = [
        "You are scoring candidate items for a recommender system based on user history, candidate facts, and optional failure lessons.\n"
        if using_memory else
        "You are scoring candidate items for a recommender system based only on user history and candidate facts.\n",
        "Inputs:\n",
        "User recent history:\n",
    ]
    if history_items:
        parts.extend(f"- title: {x['title']}; category: {x['category']}\n" for x in history_items)
    else:
        parts.append("- No user history.\n")
    if using_memory:
        parts.append(
            "Failure lessons (corrective guidance learned from past ranking mistakes; "
            "apply a lesson only when it is relevant to the current history and candidates):\n"
        )
        for title, lessons in (
            ("Lessons from this user's own past ranking mistakes:", own_lessons),
            ("Lessons from similar users' past ranking mistakes:", nbr_lessons),
        ):
            parts.append(f"{title}\n")
            if lessons:
                parts.extend(f"- {lesson}\n" for lesson in lessons)
            else:
                parts.append("- (none)\n")
    parts.append("Candidate Items:\n")
    parts.extend(
        f"- candidate_id: C{i:02d}, title: {c['title']}, category: {c['category']}\n"
        for i, c in enumerate(candidates, 1)
    )
    parts.append(
        "\nOutput requirements:\n"
        "- Return ONLY valid compact JSON. No markdown.\n"
        "- Output one score row for every candidate_id exactly once.\n"
        "- Score is a number from 0.0 to 1.0.\n"
        "- Rationale must be <= 8 words.\n"
        + ("- Base scoring on recent history, candidate facts, and the failure lessons that apply.\n"
           if using_memory else "- Base scoring on recent history and candidate facts.\n")
        + "- If history is weak, prefer broader category relevance.\n"
        "\nJSON format:\n"
        "{\n"
        '  "scores": [\n'
        '    {"candidate_id": "C01", "score": 0.0, "rationale": "short reason"}\n'
        "  ],\n"
        '  "reasoning": "one short sentence"\n'
        "}\n"
    )
    return "".join(parts)


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

def extract_json(text: str) -> Dict[str, Any]:
    text = str(text or "").strip()

    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0]
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0]

    start = text.find("{")
    end = text.rfind("}") + 1

    if start >= 0 and end > start:
        text = text[start:end]

    return json.loads(text)


def recover_score_rows(text: str) -> List[Dict[str, Any]]:
    """Recover alias score rows from malformed JSON."""
    pattern = re.compile(
        r'"candidate_id"\s*:\s*"?(C\d{2})"?\s*,\s*"score"\s*:\s*"?([0-9]*\.?[0-9]+)"?',
        re.I,
    )
    return [
        {"candidate_id": m.group(1).upper(), "score": float(m.group(2)), "rationale": "Recovered from malformed JSON"}
        for m in pattern.finditer(str(text or ""))
    ]


def parse_ranking(raw: str, candidate_ids: List[int]):
    """Map C01.. aliases back to item ids; missing candidates go last in frozen order."""
    try:
        rows = extract_json(raw).get("scores", [])
    except Exception:
        rows = recover_score_rows(raw)

    alias_to_item = {f"C{i:02d}": int(item_id) for i, item_id in enumerate(candidate_ids, 1)}
    original_index = {int(item_id): idx for idx, item_id in enumerate(candidate_ids)}
    seen, parsed = set(), []

    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        item_id = alias_to_item.get(str(row.get("candidate_id", "")).upper().strip())
        if item_id is None or item_id in seen:
            continue
        try:
            score = float(row.get("score", 0.0))
        except Exception:
            score = 0.0
        parsed.append({"item_id": item_id, "score": max(0.0, min(1.0, score)),
                       "rationale": str(row.get("rationale", ""))[:180]})
        seen.add(item_id)

    valid = len(seen) == len(candidate_ids)
    for item_id in candidate_ids:
        if int(item_id) not in seen:
            parsed.append({"item_id": int(item_id), "score": -1.0, "rationale": "Missing from LLM output"})

    parsed.sort(key=lambda x: (-x["score"], original_index[x["item_id"]]))
    return [row["item_id"] for row in parsed], valid, parsed


# ---------------------------------------------------------------------------
# Metrics / persistence
# ---------------------------------------------------------------------------

def metrics(positions: List[int]) -> Dict[str, float]:
    if not positions:
        return {}

    n = len(positions)
    out = {}

    for k in (1, 3, 5, 10):
        out[f"Hit@{k}"] = (
            sum(pos < k for pos in positions)
            / n
        )
        out[f"NDCG@{k}"] = (
            sum(
                (1.0 / math.log2(pos + 2))
                if pos < k else 0.0
                for pos in positions
            )
            / n
        )

    out["MRR"] = (
        sum(
            1.0 / (pos + 1)
            for pos in positions
        )
        / n
    )

    return out


def append_jsonl(
    path: str,
    rows: List[Dict[str, Any]],
) -> None:
    os.makedirs(
        os.path.dirname(path) or ".",
        exist_ok=True,
    )

    with open(
        path,
        "a",
        encoding="utf-8",
    ) as f:
        for row in rows:
            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )


def load_resume(
    path: str,
):
    done = set()
    rows = []

    if os.path.exists(path):
        with open(
            path,
            "r",
            encoding="utf-8",
        ) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                row = json.loads(line)
                done.add(int(row["user_id"]))
                rows.append(row)

    return done, rows



# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def select_lessons(args, llm, requests: List[Dict[str, Any]]) -> None:
    """Fill req["selected"] for a batch of requests (Stage 1)."""
    pending = []
    for req in requests:
        pool = req["pool"]
        if not pool:
            req["selected"] = []
        elif args.selector == "random":
            req["selected"] = random_selection(pool, args.max_lesson_facts, args.seed)
        elif args.selector == "all":
            req["selected"] = pool[:args.max_lesson_facts]
        else:
            pending.append(req)

    if not pending:
        return

    prompts = [
        build_selector_prompt(r["history"], r["candidate_items"], r["pool"],
                              args.max_lesson_facts, args.selector_min_relevance)
        for r in pending
    ]
    outputs = llm.generate_batch(prompts, args.selector_max_new_tokens)
    for req, raw in zip(pending, outputs):
        selected, valid = parse_selector(raw, req["pool"], args.max_lesson_facts, args.selector_min_relevance)
        if not valid:
            # Fail open to the first L pool lessons so a malformed answer never drops memory.
            selected = req["pool"][:args.max_lesson_facts]
        req["selected"] = selected
        req["selector_valid"] = valid


def main(args) -> None:
    seed_all(args.seed)

    dataset = RecDataset(args.data_path, seed=args.seed)
    dataset.load_item_metadata()

    users = load_eval_users(args.eval_user_list, dataset, args.max_users, args.seed)
    candidates = load_or_make_candidates(dataset, users, args.n_candidates, args.seed, args.candidate_file)
    pools = load_lesson_pools(args.lessons_file)

    mode = f"FMRec (selector={args.selector}, L={args.max_lesson_facts})" if args.lessons_file else "LLM ranker without memory"
    print(f"Mode={mode}; users={len(users)}; candidates={args.n_candidates}; batch={args.batch_size}")

    os.makedirs(args.output_dir, exist_ok=True)
    result_path = os.path.join(args.output_dir, "per_user_results.jsonl")

    if args.resume:
        done, old_rows = load_resume(result_path)
    else:
        done, old_rows = set(), []
        if os.path.exists(result_path):
            os.remove(result_path)

    pending = [uid for uid in users if uid not in done]
    llm = make_llm(args)
    new_rows = []
    pbar = tqdm(total=len(pending), desc="Rank")

    for start in range(0, len(pending), args.batch_size):
        batch_users = pending[start:start + args.batch_size]
        requests = []
        for uid in batch_users:
            candidate_ids = [int(x) for x in candidates[uid]["candidates"]]
            requests.append({
                "uid": uid,
                "target": int(candidates[uid]["target"]),
                "candidates": candidate_ids,
                "candidate_items": [get_item(dataset, iid) for iid in candidate_ids],
                "history": get_history_items(dataset, uid, args.history_items),
                "pool": pools.get(uid, []),
            })

        select_lessons(args, llm, requests)

        for req in requests:
            own = [render_lesson(r) for r in req["selected"] if r.get("source_type") == "personal"]
            nbr = [render_lesson(r) for r in req["selected"] if r.get("source_type") != "personal"]
            req["prompt"] = build_ranking_prompt(req["history"], req["candidate_items"], own, nbr)

        raw_outputs = llm.generate_batch([r["prompt"] for r in requests], args.max_new_tokens)
        parsed = [parse_ranking(raw, req["candidates"]) for raw, req in zip(raw_outputs, requests)]

        bad = [idx for idx, result in enumerate(parsed) if not result[1]]
        for _ in range(args.max_retries):
            if not bad:
                break
            retry_prompts = [
                requests[idx]["prompt"]
                + "\n\nThe previous response was invalid. Return exactly one score object "
                  "for every candidate_id."
                for idx in bad
            ]
            retry_outputs = llm.generate_batch(retry_prompts, args.max_new_tokens)
            new_bad = []
            for local_idx, global_idx in enumerate(bad):
                parsed[global_idx] = parse_ranking(retry_outputs[local_idx], requests[global_idx]["candidates"])
                if not parsed[global_idx][1]:
                    new_bad.append(global_idx)
            bad = new_bad

        batch_rows = []
        for req, (ranking, valid, score_rows) in zip(requests, parsed):
            target = req["target"]
            position = ranking.index(target) if target in ranking else len(ranking)
            batch_rows.append({
                "user_id": req["uid"],
                "target": target,
                "candidates": req["candidates"],
                "ranking": ranking,
                "rank_position": position,
                "valid_output": valid,
                "n_history_items": len(req["history"]),
                "pool_size": len(req["pool"]),
                "pool_personal": sum(r.get("source_type") == "personal" for r in req["pool"]),
                "n_memory_facts": len(req["selected"]),
                "selected_memory_ids": [r["memory_id"] for r in req["selected"]],
                "selected_sources": [r.get("source_type", "") for r in req["selected"]],
                "memory_facts": [render_lesson(r) for r in req["selected"]],
                "selector_valid": req.get("selector_valid"),
                "scores": score_rows,
            })

        append_jsonl(result_path, batch_rows)
        new_rows.extend(batch_rows)
        pbar.update(len(batch_users))

    pbar.close()

    user_set = set(users)
    rows = [row for row in old_rows + new_rows if int(row["user_id"]) in user_set]
    positions = [int(row["rank_position"]) for row in rows]
    selected_total = sum(row.get("n_memory_facts", 0) for row in rows)

    summary = {
        "mode": mode,
        "model": args.model_name,
        "selector": args.selector if args.lessons_file else None,
        "max_lesson_facts": args.max_lesson_facts,
        "n_users": len(rows),
        "n_candidates": args.n_candidates,
        "history_items": args.history_items,
        "seed": args.seed,
        "lessons_file": args.lessons_file,
        "memory_coverage": sum(row.get("n_memory_facts", 0) > 0 for row in rows) / len(rows) if rows else 0.0,
        "avg_pool_size": sum(row.get("pool_size", 0) for row in rows) / len(rows) if rows else 0.0,
        "avg_selected_lessons": selected_total / len(rows) if rows else 0.0,
        "selected_personal_share": (
            sum(row.get("selected_sources", []).count("personal") for row in rows) / selected_total
            if selected_total else 0.0
        ),
        "valid_output_rate": sum(bool(row.get("valid_output")) for row in rows) / len(rows) if rows else 0.0,
        "metrics": metrics(positions),
        "llm_stats": llm.stats(),
    }

    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--data_path", default="data/processed/software/software.inter")
    p.add_argument("--output_dir", default="results/llmrank_fmrec_software")
    p.add_argument("--eval_user_list", default="data/eval_user_samples/eval_user_sample_1k_software.json")
    p.add_argument("--candidate_file", default="results/software_candidates_1k_test.json")
    p.add_argument("--lessons_file", default=None,
                   help="retrieved_lessons_by_user.jsonl from retrieve_fmrec_lessons.py; omit for no memory.")

    add_llm_args(p)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_new_tokens", type=int, default=1000)
    p.add_argument("--selector_max_new_tokens", type=int, default=900)
    p.add_argument("--max_retries", type=int, default=1)
    p.add_argument("--n_candidates", type=int, default=20)
    p.add_argument("--history_items", type=int, default=5,
                   help="Most recent TRAIN interactions shown to the selector and the ranker.")

    p.add_argument("--selector", choices=["llm", "random", "all"], default="llm")
    p.add_argument("--max_lesson_facts", type=int, default=3, help="L, the maximum number of lessons in the prompt.")
    p.add_argument("--selector_min_relevance", type=float, default=0.60)
    p.add_argument("--max_users", type=int, default=None)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--resume", action="store_true")

    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
