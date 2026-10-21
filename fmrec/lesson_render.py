"""Lesson rendering, ranking prompt and selector backfill for the opt-in pool improvements."""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from fmrec.pool_options import PoolOptions
from fmrec.prompts import _format_compact_candidate_lines, _format_compact_history_lines

_PREFIX_RE = re.compile(r"After preceding observed items (.*?), the recorded next item was", re.S)


def short_title(title: Any, max_words: int) -> str:
    words = re.sub(r"\s+", " ", str(title or "")).strip().split()
    if max_words > 0 and len(words) > max_words:
        return " ".join(words[:max_words]) + "..."
    return " ".join(words)


def prefix_titles(fact: str) -> List[str]:
    match = _PREFIX_RE.search(str(fact or ""))
    if not match:
        return []
    return [t.strip().strip("'") for t in match.group(1).split("'; '") if t.strip().strip("'")]


def is_own_lesson(row: Dict[str, Any]) -> bool:
    return "same_user" in (row.get("sources") or [])


def render_lesson(
    row: Dict[str, Any],
    opts: PoolOptions,
    alias_by_item_id: Optional[Dict[str, str]] = None,
    with_candidate_links: bool = True,
) -> str:
    """Contrast-first lesson text: what was chosen, what the ranker picked instead.

    `rule_first` instead puts the reflection rule ahead of the stored factual
    sentence, cut to the same 220 characters as the original prompt.
    """
    if opts.lesson_render == "rule_first":
        fact = re.sub(r"\s+", " ", str(row.get("safe_fact", ""))).strip()
        rule = row.get("reflection_rule")
        return (f"Rule: {rule} Evidence: {fact}" if rule else fact)[:220]
    alias_by_item_id = alias_by_item_id or {}
    n_words = opts.lesson_title_words
    own = is_own_lesson(row)
    chosen = short_title(row.get("correct_item_title") or row.get("prefer"), n_words)
    picked = short_title(row.get("wrong_item_title") or row.get("avoid"), n_words)
    prefix = prefix_titles(row.get("safe_fact", ""))[-opts.lesson_prefix_items:] if opts.lesson_prefix_items > 0 else []
    after = "; ".join(f"'{short_title(t, n_words)}'" for t in prefix)
    who = "This user" if own else "A similar user"
    text = f"{who} chose '{chosen}'" + (f" after {after}" if after else "")
    hide_pick = opts.cf_candidate_hint and not own and bool(row.get("direct_wrong_candidate"))
    if picked and not hide_pick:
        text += f", but the ranker had picked '{picked}'"
    text += "."
    if row.get("reflection_rule"):
        text += f" Lesson: {row['reflection_rule']}"
    if with_candidate_links:
        if opts.cf_candidate_hint and row.get("direct_correct_candidate"):
            alias = alias_by_item_id.get(str(row.get("correct_item_id", "")))
            if alias:
                text += f" That chosen item is candidate {alias}."
        if opts.memory_guidance:
            linked = [alias_by_item_id[c] for c in row.get("selector_supported_candidate_ids") or [] if c in alias_by_item_id]
            if linked:
                text += f" Relevant to: {', '.join(dict.fromkeys(linked))}."
    return text


MEMORY_GUIDANCE = (
    "Memory facts are past ranking mistakes. Each says which item a user actually chose next and which "
    "item a ranker wrongly preferred instead. Use them as corrective hints: favour candidates that resemble "
    "the chosen item and do not over-rank candidates that resemble the wrongly preferred item. "
    "Mistakes of this user are the most reliable; similar-user mistakes apply only where they match this user's history.\n"
)


def build_pool_score_prompt(
    history_items: List[Dict[str, Any]],
    aliased_candidates: List[Dict[str, Any]],
    memory_lines: List[str],
    user_profile_payload: Optional[Dict[str, Any]],
    opts: PoolOptions,
    prompt_sample: str = "",
    memory_sections: Optional[List[Tuple[str, List[str]]]] = None,
) -> str:
    """compact_score prompt with optional memory guidance and a 0-100 score scale.

    `memory_sections` (--split_lessons_by_source) replaces the flat fact list with titled groups:
    the target user's own lessons and similar users' lessons.
    """
    using_memory = bool(memory_lines)
    parts = [
        "You are scoring candidate items for a recommender system based on user history, candidate facts, and optional memory facts.\n"
        if using_memory else
        "You are scoring candidate items for a recommender system based only on user history and candidate facts.\n"
    ]
    if prompt_sample:
        parts.append(str(prompt_sample).strip() + "\n")
    parts.append("Inputs:\n")
    if user_profile_payload:
        parts.append("User Memory Profile:\n")
        parts.append(json.dumps(user_profile_payload, ensure_ascii=False, indent=2) + "\n")
    parts.append("User recent history:\n")
    parts.append(_format_compact_history_lines(history_items) + "\n")
    if using_memory and memory_sections is not None:
        parts.append(SPLIT_LESSON_HEADER)
        for title, lines in memory_sections:
            parts.append(f"{title}\n")
            for line in lines or ["(none)"]:
                parts.append(f"- {line}\n")
    elif using_memory:
        if opts.memory_guidance:
            parts.append("Memory Facts (past ranking mistakes):\n")
            parts.append(MEMORY_GUIDANCE)
        else:
            parts.append("Memory Facts:\n")
        for line in memory_lines[:5]:
            parts.append(f"- {line}\n")
    parts.append("Candidate Items:\n")
    parts.append(_format_compact_candidate_lines(aliased_candidates) + "\n")
    if opts.score_scale == 100:
        score_rule = "- Score is an integer from 0 to 100. Give different candidates different scores where possible.\n"
        example = '    {"candidate_id": "C01", "score": 0, "rationale": "short reason"}\n'
    else:
        score_rule = "- Score is a number from 0.0 to 1.0.\n"
        example = '    {"candidate_id": "C01", "score": 0.0, "rationale": "short reason"}\n'
    basis = (
        "- Base scoring on recent history, candidate facts, and the memory facts that apply.\n"
        if (using_memory and opts.memory_guidance) else
        "- Base scoring on recent history and candidate facts.\n"
    )
    parts.append(
        "\nOutput requirements:\n"
        "- Return ONLY valid compact JSON. No markdown.\n"
        "- Output one score row for every candidate_id exactly once.\n"
        + score_rule +
        "- Rationale must be <= 8 words.\n"
        + basis +
        "- If history is weak, prefer broader category relevance.\n"
        "\nJSON format:\n"
        "{\n"
        '  "scores": [\n'
        + example +
        "  ],\n"
        '  "reasoning": "one short sentence"\n'
        "}\n"
    )
    return "".join(parts)


SPLIT_LESSON_HEADER = (
    "Failure lessons (corrective guidance learned from past ranking mistakes; "
    "apply a lesson only when it is relevant to the current history and candidates):\n"
)
OWN_LESSONS_TITLE = "Lessons from this user's own past ranking mistakes:"
NBR_LESSONS_TITLE = "Lessons from similar users' past ranking mistakes:"


def split_memory_sections(
    memory_rows: List[Dict[str, Any]],
    opts: PoolOptions,
    alias_by_item_id: Optional[Dict[str, str]] = None,
) -> List[Tuple[str, List[str]]]:
    """Group the selected lessons into R_self and R_nbr (paper Eq. 9), rendered as usual."""
    own = [render_lesson(r, opts, alias_by_item_id) for r in memory_rows if is_own_lesson(r)]
    nbr = [render_lesson(r, opts, alias_by_item_id) for r in memory_rows if not is_own_lesson(r)]
    return [(OWN_LESSONS_TITLE, own), (NBR_LESSONS_TITLE, nbr)]


def legacy_memory_lines(facets: List[str]) -> List[str]:
    """The exact memory text the original compact_score prompt shows."""
    return [re.sub(r"\s+", " ", str(text)).strip()[:220] for text in facets]


def rescale_scores(raw_scores: Any, scale: int) -> Any:
    if scale == 1 or not isinstance(raw_scores, list):
        return raw_scores
    out = []
    for row in raw_scores:
        if isinstance(row, dict) and "score" in row:
            row = dict(row)
            try:
                row["score"] = float(row["score"]) / scale
            except Exception:
                pass
        out.append(row)
    return out


def _coverage(row: Dict[str, Any]) -> float:
    matched = set(row.get("history_profile_matches") or []) | set(row.get("candidate_matches") or [])
    n_terms = int(row.get("concrete_term_count") or 0)
    return len(matched) / n_terms if n_terms > 0 else 0.0


def backfill_selection(
    selected_rows: List[Tuple[str, Dict[str, Any]]],
    below_threshold: List[Tuple[float, str]],
    memory_by_id: Dict[str, Tuple[str, Dict[str, Any]]],
    candidate_fact_rows: List[Tuple[str, Dict[str, Any]]],
    top_k: int,
    mode: str,
) -> Tuple[List[Tuple[str, Dict[str, Any]]], Dict[str, List[str]]]:
    """Fill selector slots up to top_k without changing the rows already chosen."""
    added = {"relevance": [], "coverage": []}
    chosen = {str(r.get("memory_id", "")) for _, r in selected_rows}
    out = list(selected_rows)
    for relevance, memory_id in sorted(below_threshold, key=lambda x: (-x[0], x[1])):
        if len(out) >= top_k:
            break
        if memory_id in chosen or memory_id not in memory_by_id:
            continue
        safe_fact, row = memory_by_id[memory_id]
        row["selector_relevance"] = relevance
        row["selector_backfill"] = "relevance"
        out.append((safe_fact, row))
        chosen.add(memory_id)
        added["relevance"].append(memory_id)
    if mode == "relevance_coverage" and len(out) < top_k:
        rest = [(f, r) for f, r in candidate_fact_rows if str(r.get("memory_id", "")) not in chosen]
        rest.sort(key=lambda fr: (-_coverage(fr[1]), -float(fr[1].get("confidence") or 0.0), str(fr[1].get("memory_id", ""))))
        for safe_fact, row in rest:
            if len(out) >= top_k:
                break
            row["selector_backfill"] = "coverage"
            out.append((safe_fact, row))
            chosen.add(str(row.get("memory_id", "")))
            added["coverage"].append(str(row.get("memory_id", "")))
    return out, added
