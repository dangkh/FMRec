"""Opt-in LLM reflection that turns a factual failure into an attribute-level rule (paper Eq. 3)."""

from typing import Any, Dict, List

from fmrec.common import extract_json_object, normalize_evidence_terms
from fmrec.llm_client import RecommendationMemorySystem
from fmrec.prompts import _history_item_infos
from fmrec.records import FailureLesson, PairwiseItemState

REFLECTED_MODE = "fixed_factual_template+llm_reflection"


def reflect_lesson(
    memory_system: RecommendationMemorySystem,
    lesson: FailureLesson,
    prefix_item_ids: List[str],
    observed_item: PairwiseItemState,
    selected_item: PairwiseItemState,
    items_meta: Dict[str, Dict[str, Any]],
) -> bool:
    """Add a reusable rule to `lesson` in place. Returns False (lesson unchanged) on failure."""
    history = _history_item_infos([str(x) for x in prefix_item_ids][-5:], items_meta)
    history_lines = "\n".join(
        f"- {str(row.get('title', ''))[:120]}; category: {str(row.get('category', ''))[:60]}" for row in history
    ) or "- (no earlier items)"
    prompt = f"""You analyse a recommendation mistake to extract a reusable rule.

User's preceding items (oldest to newest):
{history_lines}

The user actually chose next: "{observed_item.title[:150]}" (category: {observed_item.category[:60]})
A ranker had instead picked: "{selected_item.title[:150]}" (category: {selected_item.category[:60]})

Write a short rule (at most 30 words) about item attributes such as genre, platform, product type, brand,
format or use-case that explains why the chosen item fits this history better than the picked one.
Do not copy full titles.

Return ONLY JSON:
{{"rule": "...", "prefer_attributes": ["..."], "avoid_attributes": ["..."]}}"""
    try:
        raw = memory_system.qwen_generate(
            prompt=prompt,
            role_prompt="You extract reusable recommendation rules. Return JSON only.",
            max_new_tokens=220,
            json_mode=True,
            call_type="lesson_reflection",
        )
        parsed = extract_json_object(raw)
        rule = " ".join(str(parsed.get("rule") or "").split())
        prefer = [str(x).strip() for x in parsed.get("prefer_attributes") or [] if str(x).strip()][:6]
        avoid = [str(x).strip() for x in parsed.get("avoid_attributes") or [] if str(x).strip()][:6]
    except Exception as exc:
        memory_system.memory_diagnostics["lesson_reflection_errors"] += 1
        memory_system._trace("lesson_reflection_error", {"memory_id": lesson.memory_id, "error": str(exc)})
        return False
    if not rule:
        memory_system.memory_diagnostics["lesson_reflection_empty"] += 1
        return False
    lesson.lesson = rule[:300]
    lesson.applies_if = prefer
    lesson.do_not_apply_if = avoid
    lesson.evidence_terms = normalize_evidence_terms(list(lesson.evidence_terms or []) + prefer)[:24]
    lesson.creation_mode = REFLECTED_MODE
    memory_system.memory_diagnostics["lesson_reflection_ok"] += 1
    memory_system._trace("lesson_reflection", {"memory_id": lesson.memory_id, "prompt": prompt, "answer": raw,
                                               "rule": lesson.lesson, "prefer": prefer, "avoid": avoid})
    return True
