"""Failure-memory construction following the paper (--failure_memory_protocol paper).

The pairwise probe prompt, the LLM reflection, the lesson format and the write gate are the ones of the
`temporal_factual` protocol (memory_build.py); only the way the item pair is chosen changes:

  * positive i+  : an item sampled (seeded) from the user's TRAINING history;
  * history H_u  : the training history with that one occurrence of i+ removed, order preserved;
  * negative i-  : a catalogue item sampled (seeded), excluding every item of the user in train,
                   validation and test;
  * pair order   : seeded random order (i+ is item 1 or item 2 with equal probability);
  * trials       : `num_trials` trials per user, each failed trial yields one lesson (LLM reflection),
                   so a user has at most `num_trials` lessons.

No validation or test item is used, and no user profile is built.
"""

import hashlib
import random
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Set, Tuple

from fmrec.graph_index import MemoryGraphIndex
from fmrec.lesson_reflection import reflect_lesson
from fmrec.llm_client import RecommendationMemorySystem
from fmrec.memory_build import build_temporal_prefix_profile, temporal_failure_write_gate
from fmrec.common import normalize_evidence_terms
from fmrec.prompts import _history_item_infos
from fmrec.records import FailureLesson, PairwiseItemState


def paper_rng(seed: int, user_id: str) -> random.Random:
    digest = hashlib.sha256(f"paper_memory::{seed}::{user_id}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def sample_paper_negative(
    user_data: Dict[str, Any],
    all_item_ids: List[str],
    rng: random.Random,
    max_draws: int = 1000,
) -> Optional[str]:
    """Uniform catalogue item the user never interacted with in train, validation or test."""
    seen = {str(x) for split in ("train", "val", "test") for x in user_data.get(split, [])}
    for _ in range(max_draws):
        item_id = rng.choice(all_item_ids)
        if item_id not in seen:
            return item_id
    remaining = [item_id for item_id in all_item_ids if item_id not in seen]
    return rng.choice(remaining) if remaining else None


def paper_pairwise_choice(
    memory_system: RecommendationMemorySystem,
    user_id: str,
    history_text: str,
    pos_item: PairwiseItemState,
    neg_item: PairwiseItemState,
    pos_first: bool,
) -> Tuple[str, str]:
    """Same probe prompt as autonomous_pairwise_interaction, with the pair shown in the given order.

    Returns (chosen_item_id, raw answer). Like the original probe, an answer that does not name an item
    counts as the correct choice (no failure is recorded).
    """
    first, second = (pos_item, neg_item) if pos_first else (neg_item, pos_item)
    prompt = f"""You are an enthusiast. Here is your self-introduction: "{history_text}"

Now, you are considering to select an item from two candidates:
1. Title: {first.title}, Description: {first.memory}
2. Title: {second.title}, Description: {second.memory}
\n\n Please select the item that aligns best with your preferences and explain your choice while rejecting the other. \n Follow these steps:\n 1. Extract your preferences and dislikes from your self-introduction. \n 2. Evaluate the two items based on your preferences and how they relate to the item features.\n 3. Explain your choice, detailing the relationship between your preferences/dislikes and the item features

\n\n Important notes:
\n 1. Do not fabricate your preferences! If your self-introduction lacks relevant details, use common knowledge to guide your decision, such as item popularity. \n 2. Select one candidate, not both. \n 3. Your explanation should be specific; general preferences like genre are insufficient. Focus on the item's finer attributes and be concise! \n 4. Base your explanation on facts. If your self-introduction doesn't specify preferences, you cannot claim your decision was influenced by them."

Output format:
Chosen Item: [1 or 2]
Explanation: [Your detailed reasoning]

Important: You must choose one of these two candidates."""
    response = memory_system.qwen_generate(prompt=prompt, call_type="pairwise_choice")
    low = response.lower()
    chosen_item_id = pos_item.item_id
    if "chosen item: 1" in low:
        chosen_item_id = first.item_id
    elif "chosen item: 2" in low:
        chosen_item_id = second.item_id
    memory_system._trace("paper_pairwise_choice", {
        "user_id": user_id,
        "prompt": prompt,
        "answer": response,
        "positive_item_id": pos_item.item_id,
        "negative_item_id": neg_item.item_id,
        "positive_position": 1 if pos_first else 2,
        "chosen_item_id": chosen_item_id,
        "is_failure": chosen_item_id == neg_item.item_id,
    })
    return chosen_item_id, response


def make_paper_lesson(
    user_id: str,
    seed: int,
    trial: int,
    history_ids: List[str],
    pos_item: PairwiseItemState,
    neg_item: PairwiseItemState,
    items_meta: Dict[str, Dict[str, Any]],
) -> FailureLesson:
    """Factual lesson (same fields as make_temporal_factual_lesson); the rule is added by reflect_lesson."""
    context_ids = [str(x) for x in history_ids][-3:]
    context_rows = _history_item_infos(context_ids, items_meta)
    context_titles = [str(r.get("title", "")).strip() for r in context_rows if str(r.get("title", "")).strip()]
    context_text = "; ".join(f"'{t}'" for t in context_titles) or "the recorded history"
    factual_statement = (
        f"Given the user's other interactions {context_text}, the user chose '{pos_item.title}', "
        f"while the base ranker selected '{neg_item.title}'."
    )
    seed_key = "|".join([str(user_id), str(seed), str(trial), str(pos_item.item_id), str(neg_item.item_id), "paper_v1"])
    return FailureLesson(
        memory_id=hashlib.sha256(f"memory|{seed_key}".encode("utf-8")).hexdigest()[:16],
        source_user_id=str(user_id),
        source_event_id=hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:16],
        lesson=factual_statement[:500],
        prefer=pos_item.title[:250],
        avoid=neg_item.title[:250],
        applies_if=[],
        do_not_apply_if=[],
        evidence_terms=normalize_evidence_terms(
            context_titles + [pos_item.title, pos_item.category, neg_item.title, neg_item.category]
        )[:16],
        wrong_item_id=str(neg_item.item_id),
        correct_item_id=str(pos_item.item_id),
        wrong_item_title=neg_item.title[:300],
        correct_item_title=pos_item.title[:300],
        wrong_item_category=neg_item.category[:120],
        correct_item_category=pos_item.category[:120],
        source_user_preference=build_temporal_prefix_profile(history_ids, items_meta, max_items=3)[:500],
        failure_type="temporal_next_item_ranking_failure",
        history_item_ids=context_ids,
        confidence=1.0,
        overgeneralization_risk=0.0,
        memory_type="temporal_failure_contrast",
        observed_next_item_id=str(pos_item.item_id),
        base_selected_item_id=str(neg_item.item_id),
        creation_mode="fixed_factual_template",
        factual_statement=factual_statement[:500],
    )


def train_paper_failure_memory(
    user_id: str,
    user_data: Dict[str, Any],
    items_meta: Dict[str, Dict[str, Any]],
    memory_system: RecommendationMemorySystem,
    item_states: Dict[str, PairwiseItemState],
    graph: MemoryGraphIndex,
    seed: int,
    num_trials: int = 5,
    max_positive_interactions: int = 5,
) -> List[FailureLesson]:
    train = [str(x) for x in user_data.get("train", []) if str(x) in item_states]
    if len(train) < 2:
        return []
    rng = paper_rng(seed, str(user_id))
    all_item_ids = list(item_states.keys())
    valid_item_ids: Set[str] = set(all_item_ids)
    lessons: List[FailureLesson] = []
    for trial in range(max(0, int(num_trials))):
        pos_index = rng.randrange(len(train))
        pos_id = train[pos_index]
        history_ids = train[:pos_index] + train[pos_index + 1:]
        neg_id = sample_paper_negative(user_data, all_item_ids, rng)
        pos_first = rng.random() < 0.5
        if neg_id is None:
            continue
        pos_item, neg_item = item_states[pos_id], item_states[neg_id]
        history_for_prompt = history_ids[-max(1, int(max_positive_interactions)):]
        history_text = build_temporal_prefix_profile(
            history_for_prompt, items_meta, max_items=max_positive_interactions
        )
        chosen, _ = paper_pairwise_choice(
            memory_system, str(user_id), history_text, pos_item, neg_item, pos_first,
        )
        memory_system.memory_diagnostics["paper_trials"] += 1
        if chosen != neg_id:
            continue
        lesson = make_paper_lesson(str(user_id), seed, trial, history_for_prompt, pos_item, neg_item, items_meta)
        passed, reason = temporal_failure_write_gate(lesson, valid_item_ids=valid_item_ids)
        memory_system._trace("paper_memory_write_gate", {
            "user_id": str(user_id), "trial": trial, "passed": passed, "reason": reason,
        })
        if not passed:
            continue
        reflect_lesson(memory_system, lesson, history_for_prompt, pos_item, neg_item, items_meta)
        graph.add_lesson(lesson)
        lessons.append(lesson)
        memory_system.memory_diagnostics["paper_failures"] += 1
        memory_system._trace("paper_memory_added", {
            "lesson": asdict(lesson),
            "provenance": {"trial": trial, "positive_position": 1 if pos_first else 2, "split": "train"},
        })
    return lessons
