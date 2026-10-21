#!/usr/bin/env python3
"""
Build FMRec failure lessons (paper Section 3.2) from the TRAINING split only.

For each user and each of --num_trials trials:
    positive i+  = an item sampled (seeded) from the user's training history
    history H_u  = the training history with that one occurrence of i+ removed,
                   order preserved
    negative i-  = a catalogue item sampled (seeded), excluding every item the
                   user has in train, validation or test
    the pair is shown to the LLM ranker in a seeded random order (A/B) with H_u.

If the LLM chooses i-, the trial is a failure and the LLM reflects on it:
    l_u = g_ref(H_u, i+, i-)
a structured lesson stating the preference the ranker missed and the
characteristic of the wrongly chosen item. Each failed trial yields one lesson,
so a user has at most --num_trials lessons.

Outputs:
    failure_memory.jsonl
    lessons_by_user.jsonl
    audit.jsonl
    summary.json

No LightGCN is trained or used here.
No validation or test item is used to construct a lesson.
No warm-up or test-time reflection is performed.
"""

import argparse
import hashlib
import html
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from src.data import RecDataset
except ModuleNotFoundError as e:
    raise RuntimeError(
        "Cannot import MemRec `src` package.\n"
        "Place this file inside <MemRec>/scripts/."
    ) from e

from scripts.llm_backend import add_llm_args, make_llm


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def user_seed(seed: int, user_id: int, salt: str) -> int:
    raw = f"{seed}::{user_id}::{salt}".encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:16], 16) % (2 ** 32)


def clean_text(value: Any, max_chars: int = 0) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        value = " ".join(str(x) for x in value if str(x).strip())
    elif isinstance(value, dict):
        value = " ".join(str(x) for x in value.values() if str(x).strip())

    text = html.unescape(str(value))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if max_chars > 0 and len(text) > max_chars:
        text = text[:max_chars].rstrip() + "..."
    return text


def extract_json(text: str) -> Dict[str, Any]:
    text = str(text or "").strip()

    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0]
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0]

    start, end = text.find("{"), text.rfind("}") + 1
    if start >= 0 and end > start:
        text = text[start:end]

    return json.loads(text)


def append_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_users(
    dataset: RecDataset,
    scope: str,
    eval_user_list: Optional[str],
    max_users: Optional[int],
) -> List[int]:
    if scope == "eval":
        if not eval_user_list:
            raise ValueError("--eval_user_list is required when --user_scope eval")

        with open(eval_user_list, "r", encoding="utf-8") as f:
            obj = json.load(f)

        ids = obj.get("user_ids") if isinstance(obj, dict) else obj
        if ids is None:
            raise ValueError(f"No user_ids found in {eval_user_list}")

        users = [int(x) for x in ids]
    else:
        users = list(dataset.train_data.keys())

    users = [
        u for u in users
        if dataset.train_data.get(u) and dataset.valid_data.get(u) is not None
    ]

    if max_users is not None and max_users > 0:
        users = users[:max_users]

    return users


def get_instruction(dataset: RecDataset, uid: int, use_instruction: bool) -> str:
    if not use_instruction or not dataset.instructions:
        return ""

    return clean_text(
        dataset.instructions.get(uid, {}).get("instruction", ""),
        1200,
    )


def item_info(
    dataset: RecDataset,
    item_id: int,
    description_chars: int = 200,
) -> Dict[str, Any]:
    meta = (dataset.item_metadata or {}).get(int(item_id), {})
    value = lambda key: "" if str(meta.get(key, "")).lower() in {"", "nan", "none"} else meta.get(key, "")

    return {
        "item_id": int(item_id),
        "title": (
            clean_text(value("title"), 300)
            or f"Item {item_id}"
        ),
        "category": clean_text(value("category"), 100) or "Unknown",
        "description": clean_text(
            value("description"),
            description_chars,
        ),
    }


def format_history(dataset: RecDataset, item_ids: List[int]) -> str:
    """
    Full observed TRAIN history. No arbitrary last-5/last-10 cutoff.
    """
    lines = []

    for idx, item_id in enumerate(item_ids, 1):
        info = item_info(dataset, int(item_id), description_chars=0)
        lines.append(f"{idx}. {info['title']} (category: {info['category']})")

    return "\n".join(lines) if lines else "No observed history."


def sample_trial_positive(
    dataset: RecDataset,
    uid: int,
    seed: int,
    probe_index: int,
) -> Dict[str, Any]:
    """
    Sample the trial's positive from the TRAINING history (seeded per user and
    trial) and return it with H_u = training history minus that one occurrence,
    order preserved.
    """
    train_ids = [int(x) for x in dataset.train_data[uid]]
    rng = random.Random(
        user_seed(seed, uid, f"trial_positive_{probe_index}")
    )
    pos_index = rng.randrange(len(train_ids))

    return {
        "positive_id": train_ids[pos_index],
        "history_ids": train_ids[:pos_index] + train_ids[pos_index + 1:],
    }


def sample_trial_negative(
    dataset: RecDataset,
    uid: int,
    seed: int,
    probe_index: int,
    max_failure_probes: int,
) -> int:
    """
    Return a deterministic DISTINCT negative for this probe.

    probe_index is zero-based.

    We sample an ordered list of negatives once deterministically:
        [neg_probe_1, neg_probe_2, ..., neg_probe_R]

    and return the requested position.

    Every known positive is excluded:
        train + valid + test
    """
    positives = set(int(x) for x in dataset.get_user_all_items(uid))

    if dataset.item_metadata:
        catalog = [int(x) for x in dataset.item_metadata.keys()]
    else:
        catalog = list(range(dataset.n_items))

    pool = [iid for iid in catalog if iid not in positives]

    if len(pool) <= probe_index:
        raise ValueError(
            f"User {uid}: only {len(pool)} negatives available, "
            f"cannot run probe {probe_index + 1}"
        )

    rng = random.Random(
        user_seed(seed, uid, "trial_negative_sequence")
    )

    n_draws = min(max_failure_probes, len(pool))
    negatives = rng.sample(pool, n_draws)

    return int(negatives[probe_index])


def build_failure_detection_prompt(
    dataset: RecDataset,
    uid: int,
    history_ids: List[int],
    positive_id: int,
    negative_id: int,
    instruction: str,
    seed: int,
    probe_index: int,
) -> Dict[str, Any]:
    history_text = format_history(dataset, history_ids)

    positive = item_info(dataset, positive_id)
    negative = item_info(dataset, negative_id)

    # Different deterministic A/B ordering per probe.
    rng = random.Random(
        user_seed(seed, uid, f"pair_order_probe_{probe_index}")
    )

    pair = [
        ("positive", positive),
        ("negative", negative),
    ]
    rng.shuffle(pair)

    label_to_kind = {
        "A": pair[0][0],
        "B": pair[1][0],
    }
    label_to_item = {
        "A": pair[0][1],
        "B": pair[1][1],
    }

    prompt = f"""You are making a recommendation decision from observed user evidence.

Observed training history (oldest to newest):
{history_text}

Current user instruction:
{instruction or "No additional instruction was provided."}

Candidate A:
Title: {label_to_item["A"]["title"]}
Category: {label_to_item["A"]["category"]}

Candidate B:
Title: {label_to_item["B"]["title"]}
Category: {label_to_item["B"]["category"]}

Choose the ONE candidate that better matches the user's preference evidenced by
the observed history and instruction.

Return ONLY valid JSON:
{{"choice": "A", "reason": "brief evidence-based reason"}}

Rules:
- choice must be exactly "A" or "B";
- do not assume either candidate is the item the user actually chose;
- ground the decision only in the provided user evidence and candidate facts.
"""

    return {
        "prompt": prompt,
        "probe_index": probe_index + 1,
        "history_ids": history_ids,
        "positive": positive,
        "negative": negative,
        "label_to_kind": label_to_kind,
        "label_to_item": label_to_item,
    }


def build_generalization_prompt(
    dataset: RecDataset,
    instruction: str,
    history_ids: List[int],
    positive: Dict[str, Any],
    negative: Dict[str, Any],
    decision_reason: str,
) -> str:
    history_text = format_history(dataset, history_ids)

    return f"""A recommendation ranker made the following mistake.

Observed training history (oldest to newest):
{history_text}

Current user instruction:
{instruction or "No additional instruction was provided."}

Item the user actually interacted with (held out from the history above):
Title: {positive["title"]}
Category: {positive["category"]}

Item the ranker incorrectly preferred:
Title: {negative["title"]}
Category: {negative["category"]}

Ranker's reason:
{decision_reason or "No reliable reason was produced."}

Reflect on this failure and derive ONE transferable corrective lesson that
states (1) the user preference the ranker missed and (2) the characteristic of
the incorrectly preferred item that led to the error. The lesson should help
rank future candidate sets for this user or collaboratively similar users.

Return ONLY valid JSON:
{{"lesson": "one concise transferable lesson", "confidence": 0.0}}

Rules:
- use only evidence supported by the history, instruction, and item facts;
- abstract away from item IDs and exact item titles;
- describe transferable preference attributes or ranking behavior;
- do not infer demographics or unsupported preferences;
- do not merely restate that the recorded item was correct;
- keep the lesson under 45 words;
- confidence must be between 0 and 1;
- if evidence is insufficient for a meaningful transferable lesson,
  return {{"lesson": "NONE", "confidence": 0.0}}.
"""


def parse_pairwise_choice(raw: str) -> Dict[str, Any]:
    try:
        obj = extract_json(raw)
        choice = str(obj.get("choice", "")).strip().upper()
        reason = clean_text(obj.get("reason", ""), 500)
    except Exception:
        choice, reason = "", ""

    if choice not in {"A", "B"}:
        m = re.search(
            r'\bchoice\b[^AB]{0,20}\b([AB])\b',
            str(raw),
            re.I,
        )
        choice = m.group(1).upper() if m else ""

    return {
        "valid": choice in {"A", "B"},
        "choice": choice,
        "reason": reason,
    }


def parse_generalized_lesson(raw: str) -> Dict[str, Any]:
    try:
        obj = extract_json(raw)
        lesson = clean_text(obj.get("lesson", ""), 700)
        confidence = float(obj.get("confidence", 0.0))
    except Exception:
        return {
            "valid": False,
            "lesson": "",
            "confidence": 0.0,
        }

    confidence = max(0.0, min(1.0, confidence))
    valid = bool(lesson) and lesson.upper() != "NONE"

    return {
        "valid": valid,
        "lesson": lesson if valid else "",
        "confidence": confidence if valid else 0.0,
    }


def build_lessons(args) -> None:
    seed_all(args.seed)

    dataset = RecDataset(args.data_path, seed=args.seed)
    dataset.load_item_metadata()
    dataset.load_instructions()

    users = load_users(
        dataset,
        args.user_scope,
        args.eval_user_list,
        args.max_users,
    )

    print(
        f"Lesson-source users: {len(users)} "
        f"(scope={args.user_scope})"
    )
    print(
        f"Failure mining budget: "
        f"{args.num_trials} pairwise trials/user "
        f"(each failure yields one lesson)"
    )

    os.makedirs(args.output_dir, exist_ok=True)

    memory_path = os.path.join(
        args.output_dir,
        "failure_memory.jsonl",
    )
    direct_path = os.path.join(
        args.output_dir,
        "lessons_by_user.jsonl",
    )
    audit_path = os.path.join(
        args.output_dir,
        "audit.jsonl",
    )
    summary_path = os.path.join(
        args.output_dir,
        "summary.json",
    )

    for path in (
        memory_path,
        direct_path,
        audit_path,
    ):
        if os.path.exists(path):
            os.remove(path)

    llm = make_llm(args)

    failures: List[Dict[str, Any]] = []
    user_output: Dict[int, List[str]] = {
        uid: [] for uid in users
    }

    # ================================================================
    # Phase 1: failure mining, num_trials pairwise trials for every user.
    # ================================================================
    failures_by_probe: Dict[str, int] = {}
    attempts_by_probe: Dict[str, int] = {}
    invalid_by_probe: Dict[str, int] = {}
    positive_position_counts = {"A": 0, "B": 0}
    total_detection_probes = 0

    for probe_index in range(args.num_trials):
        round_number = probe_index + 1
        round_users = list(users)

        round_failures_before = len(failures)

        print(
            f"\nTrial {round_number}/{args.num_trials}: "
            f"{len(round_users)} users"
        )

        pbar = tqdm(
            total=len(round_users),
            desc=f"Failure probe {round_number}",
        )

        attempts_by_probe[str(round_number)] = len(round_users)
        total_detection_probes += len(round_users)

        for start in range(
            0,
            len(round_users),
            args.batch_size,
        ):
            batch_users = round_users[
                start:start + args.batch_size
            ]

            requests = []

            for uid in batch_users:
                trial = sample_trial_positive(
                    dataset=dataset,
                    uid=uid,
                    seed=args.seed,
                    probe_index=probe_index,
                )
                positive_id = trial["positive_id"]

                negative_id = sample_trial_negative(
                    dataset=dataset,
                    uid=uid,
                    seed=args.seed,
                    probe_index=probe_index,
                    max_failure_probes=args.num_trials,
                )

                instruction = get_instruction(
                    dataset,
                    uid,
                    args.use_instruction,
                )

                req = build_failure_detection_prompt(
                    dataset=dataset,
                    uid=uid,
                    history_ids=trial["history_ids"],
                    positive_id=positive_id,
                    negative_id=negative_id,
                    instruction=instruction,
                    seed=args.seed,
                    probe_index=probe_index,
                )

                req["uid"] = uid
                req["instruction"] = instruction
                requests.append(req)

            raw_outputs = llm.generate_batch(
                [r["prompt"] for r in requests],
                args.decision_max_new_tokens,
            )

            parsed = [
                parse_pairwise_choice(raw)
                for raw in raw_outputs
            ]

            # Retry malformed pairwise outputs on the SAME probe.
            bad = [
                i for i, x in enumerate(parsed)
                if not x["valid"]
            ]

            if bad and args.max_retries > 0:
                retry_prompts = [
                    requests[i]["prompt"]
                    + '\nYour previous output was invalid. '
                      'Return ONLY '
                      '{"choice":"A","reason":"brief reason"} '
                      'or '
                      '{"choice":"B","reason":"brief reason"}.'
                    for i in bad
                ]

                retry_outputs = llm.generate_batch(
                    retry_prompts,
                    args.decision_max_new_tokens,
                )

                for local_i, global_i in enumerate(bad):
                    parsed[global_i] = (
                        parse_pairwise_choice(
                            retry_outputs[local_i]
                        )
                    )

            audit_rows = []

            for req, pred, raw in zip(
                requests,
                parsed,
                raw_outputs,
            ):
                uid = req["uid"]

                chosen_kind = req[
                    "label_to_kind"
                ].get(pred["choice"], "")

                chosen_item = req[
                    "label_to_item"
                ].get(pred["choice"], {})

                is_failure = (
                    pred["valid"]
                    and chosen_kind == "negative"
                )
                if not pred["valid"]:
                    invalid_by_probe[str(round_number)] = invalid_by_probe.get(str(round_number), 0) + 1
                positive_position_counts[
                    "A" if req["label_to_kind"]["A"] == "positive" else "B"
                ] += 1

                audit_rows.append({
                    "user_id": uid,
                    "stage": "failure_detection",
                    "probe_index": round_number,
                    "valid_output": pred["valid"],
                    "choice": pred["choice"],
                    "chosen_kind": chosen_kind,
                    "chosen_item_id": (
                        chosen_item.get("item_id")
                    ),
                    "positive_item_id": (
                        req["positive"]["item_id"]
                    ),
                    "positive_label": (
                        "A" if req["label_to_kind"]["A"] == "positive" else "B"
                    ),
                    "negative_item_id": (
                        req["negative"]["item_id"]
                    ),
                    "is_failure": is_failure,
                    "reason": pred["reason"],
                    "raw_output": raw,
                })

                if is_failure:
                    # Every failed trial becomes one lesson.
                    failures.append({
                        "uid": uid,
                        "probe_index": round_number,
                        "instruction": req["instruction"],
                        "history_ids": req["history_ids"],
                        "positive": req["positive"],
                        "negative": req["negative"],
                        "decision_reason": pred["reason"],
                    })

            append_jsonl(
                audit_path,
                audit_rows,
            )

            pbar.update(len(batch_users))
            pbar.set_postfix({
                "total_failures": len(failures),
            })

        pbar.close()

        round_failures = (
            len(failures) - round_failures_before
        )

        failures_by_probe[str(round_number)] = (
            round_failures
        )

        discovered = len({
            int(x["uid"])
            for x in failures
        })

        coverage = (
            discovered / len(users)
            if users else 0.0
        )

        print(
            f"Trial {round_number}: "
            f"{round_failures} failures "
            f"({round_failures / len(users):.3f} of users); "
            f"users with >=1 failure so far={coverage:.4f}"
        )

    # ================================================================
    # Phase 2: reflect on every failure (one lesson per failed trial).
    # ================================================================
    pbar = tqdm(
        total=len(failures),
        desc="Generalize failure lessons",
    )

    n_generalized = 0

    for start in range(
        0,
        len(failures),
        args.batch_size,
    ):
        batch = failures[
            start:start + args.batch_size
        ]

        prompts = [
            build_generalization_prompt(
                dataset=dataset,
                instruction=row["instruction"],
                history_ids=row["history_ids"],
                positive=row["positive"],
                negative=row["negative"],
                decision_reason=row["decision_reason"],
            )
            for row in batch
        ]

        raw_outputs = llm.generate_batch(
            prompts,
            args.lesson_max_new_tokens,
        )

        parsed = [
            parse_generalized_lesson(raw)
            for raw in raw_outputs
        ]

        bad = [
            i for i, x in enumerate(parsed)
            if not x["valid"]
        ]

        if bad and args.max_retries > 0:
            retry_prompts = [
                prompts[i]
                + "\nThe previous answer was unusable. "
                  "If evidence supports a transferable lesson, "
                  "return exactly the requested JSON. "
                  'Otherwise return '
                  '{"lesson":"NONE","confidence":0.0}.'
                for i in bad
            ]

            retry_outputs = llm.generate_batch(
                retry_prompts,
                args.lesson_max_new_tokens,
            )

            for local_i, global_i in enumerate(bad):
                parsed[global_i] = (
                    parse_generalized_lesson(
                        retry_outputs[local_i]
                    )
                )

        memory_rows = []
        audit_rows = []

        for row, lesson_row, raw in zip(
            batch,
            parsed,
            raw_outputs,
        ):
            uid = int(row["uid"])
            positive = row["positive"]
            negative = row["negative"]

            factual_statement = (
                "Given the source user's other training interactions, "
                f"the user actually interacted with "
                f"'{positive['title']}', "
                f"while the ranker selected "
                f"'{negative['title']}'."
            )

            generalized_lesson = (
                lesson_row["lesson"]
                if lesson_row["valid"]
                else ""
            )

            event_key = (
                f"{uid}|"
                f"{positive['item_id']}|"
                f"{negative['item_id']}|"
                f"probe={row['probe_index']}|"
                f"{args.seed}"
            )

            memory_id = hashlib.sha256(
                event_key.encode()
            ).hexdigest()[:16]

            memory_rows.append({
                "memory_id": memory_id,
                "source_user_id": uid,
                "memory_type": (
                    "pairwise_failure_lesson"
                ),
                "probe_index": row["probe_index"],
                "factual_statement": factual_statement,
                "lesson": generalized_lesson,
                "confidence": lesson_row["confidence"],
                "history_item_ids": row["history_ids"],
                "correct_item_id": (
                    positive["item_id"]
                ),
                "correct_item_title": (
                    positive["title"]
                ),
                "wrong_item_id": (
                    negative["item_id"]
                ),
                "wrong_item_title": (
                    negative["title"]
                ),
                "instruction": row["instruction"],
                "decision_reason": (
                    row["decision_reason"]
                ),
                "seed": args.seed,
            })

            if generalized_lesson:
                user_output[uid].append(
                    generalized_lesson
                )
                n_generalized += 1

            audit_rows.append({
                "user_id": uid,
                "stage": "lesson_generalization",
                "probe_index": row["probe_index"],
                "memory_id": memory_id,
                "factual_statement": factual_statement,
                "lesson": generalized_lesson,
                "confidence": lesson_row["confidence"],
                "valid_lesson": bool(
                    generalized_lesson
                ),
                "raw_output": raw,
            })

        append_jsonl(
            memory_path,
            memory_rows,
        )
        append_jsonl(
            audit_path,
            audit_rows,
        )

        pbar.update(len(batch))
        pbar.set_postfix({
            "usable_lessons": n_generalized,
        })

    pbar.close()

    # Direct file for llmrank.py.
    direct_rows = [
        {
            "user_id": uid,
            "memory_facts": (
                user_output.get(uid, [])
                [:args.max_lessons_per_user]
            ),
        }
        for uid in users
    ]

    append_jsonl(
        direct_path,
        direct_rows,
    )

    users_with_failure = len({
        int(x["uid"])
        for x in failures
    })

    users_with_lesson = sum(
        bool(user_output.get(uid))
        for uid in users
    )

    summary = {
        "method": "FMRec lesson construction",
        "data_path": args.data_path,
        "user_scope": args.user_scope,
        "n_users": len(users),

        "failure_definition": (
            "Pairwise trial in which the LLM prefers a sampled catalogue "
            "negative over a held-out training item"
        ),
        "failure_mining_policy": (
            "num_trials trials per user; every failure yields one lesson"
        ),

        "uses_train_history": True,
        "uses_instruction": args.use_instruction,
        "uses_validation_as_positive": False,
        "uses_test_for_lesson_creation": False,

        "num_trials": args.num_trials,
        "invalid_outputs_by_trial": invalid_by_probe,
        "positive_shown_as": positive_position_counts,
        "total_detection_probes_executed": total_detection_probes,
        "attempts_by_probe": attempts_by_probe,
        "failures_by_probe": failures_by_probe,

        "n_detected_failures": len(failures),
        "users_with_failure": users_with_failure,

        # Important: with R>1 this is discovery coverage, not single-trial error rate.
        "failure_discovery_coverage": (
            users_with_failure / len(users)
            if users else 0.0
        ),

        "users_without_detected_failure": (
            len(users) - users_with_failure
        ),

        "n_generalized_lessons": n_generalized,
        "users_with_usable_lesson": users_with_lesson,
        "lesson_coverage": (
            users_with_lesson / len(users)
            if users else 0.0
        ),

        "llm_stats": llm.stats(),

        "outputs": {
            "failure_memory": memory_path,
            "llmrank_lessons": direct_path,
            "audit": audit_path,
        },
    }

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 80)
    print("FMRec lesson construction complete")
    print("=" * 80)
    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--data_path",
        default="data/processed/software/software.inter",
    )
    p.add_argument(
        "--output_dir",
        default="results/fmrec_lessons_software_s2027",
    )
    p.add_argument(
        "--eval_user_list",
        default="data/eval_user_samples/eval_user_sample_1k_software.json",
    )

    p.add_argument(
        "--user_scope",
        choices=["eval", "all"],
        default="eval",
    )
    p.add_argument(
        "--max_users",
        type=int,
        default=None,
    )

    add_llm_args(p)

    p.add_argument(
        "--batch_size",
        type=int,
        default=64,
    )
    p.add_argument(
        "--decision_max_new_tokens",
        type=int,
        default=128,
    )
    p.add_argument(
        "--lesson_max_new_tokens",
        type=int,
        default=160,
    )
    p.add_argument(
        "--max_retries",
        type=int,
        default=1,
    )

    p.add_argument(
        "--num_trials",
        type=int,
        default=5,
        help=(
            "Pairwise trials per user. Each trial samples a positive from "
            "the training history and a random catalogue negative; every "
            "failed trial yields one lesson."
        ),
    )

    p.add_argument(
        "--use_instruction",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    p.add_argument(
        "--max_lessons_per_user",
        type=int,
        default=5,
    )

    p.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    return p.parse_args()


if __name__ == "__main__":
    build_lessons(parse_args())
