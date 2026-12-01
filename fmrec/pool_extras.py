"""Opt-in retrieval and ranking additions for the pool-LLM path.

- LightGCN candidate prior: tie-break or fuse the LLM scores with the user-item
  LightGCN score (the same dot product the LightGCN baseline ranks by).
- Candidate-conditioned lessons: add lessons, from any user, whose chosen item
  is close to a current candidate in LightGCN item space.
- Similar-user profiles: the profile sentences of the LightGCN neighbours.
"""

from typing import Any, Dict, List, Optional, Set

import numpy as np

from fmrec.graph_index import MemoryGraphIndex
from fmrec.records import GraphRetrievedLesson, UserMemoryProfile


def lgcn_candidate_prior(graph: MemoryGraphIndex, user_id: str, candidate_ids: List[str]) -> Dict[str, float]:
    uvec = graph.lgcn_embeddings.get(str(user_id))
    if uvec is None:
        return {}
    u = np.asarray(uvec, dtype=np.float32)
    prior = {}
    for item_id in candidate_ids:
        ivec = graph.lgcn_item_embeddings.get(str(item_id))
        if ivec is not None:
            prior[str(item_id)] = float(np.dot(u, np.asarray(ivec, dtype=np.float32)))
    return prior


def rank_with_prior(parsed_scores: List[Dict[str, Any]], prior: Dict[str, float], mode: str, alpha: float) -> List[str]:
    """Re-order score rows. Rows missing from the LLM output (score -1) stay last."""
    if not prior:
        return [row["item_id"] for row in parsed_scores]
    values = list(prior.values())
    lo, hi = min(values), max(values)
    span = hi - lo if hi > lo else 1.0
    norm = {k: (v - lo) / span for k, v in prior.items()}

    def key(row: Dict[str, Any]):
        p = norm.get(row["item_id"], 0.0)
        s = float(row["score"])
        if s < 0:
            return (1, -p, row["original_index"])
        if mode == "lgcn_fusion":
            return (0, -((1.0 - alpha) * s + alpha * p), -p, row["original_index"])
        return (0, -s, -p, row["original_index"])

    return [row["item_id"] for row in sorted(parsed_scores, key=key)]


def prior_order(candidate_ids: List[str], prior: Dict[str, float]) -> List[str]:
    index = {c: i for i, c in enumerate(candidate_ids)}
    return sorted(candidate_ids, key=lambda c: (-prior.get(c, float("-inf")), index[c]))


def _unit(vec: Any) -> Optional[np.ndarray]:
    arr = np.asarray(vec, dtype=np.float32)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-12 else None


def _chosen_item_matrix(graph: MemoryGraphIndex):
    cached = getattr(graph, "_pool_extras_chosen_matrix", None)
    if cached is not None and cached[0] == len(graph.lessons):
        return cached[1], cached[2]
    ids, rows = [], []
    for memory_id, lesson in sorted(graph.lessons.items()):
        item_id = str(lesson.correct_item_id or lesson.observed_next_item_id or "")
        vec = graph.lgcn_item_embeddings.get(item_id)
        unit = _unit(vec) if vec is not None else None
        if unit is not None:
            ids.append(memory_id)
            rows.append(unit)
    matrix = np.stack(rows) if rows else np.zeros((0, 1), dtype=np.float32)
    graph._pool_extras_chosen_matrix = (len(graph.lessons), ids, matrix)
    return ids, matrix


def candidate_conditioned_lessons(
    graph: MemoryGraphIndex,
    user_id: str,
    candidate_ids: List[str],
    exclude_memory_ids: Set[str],
    k: int,
) -> List[GraphRetrievedLesson]:
    """Top-k lessons of other users whose chosen item is most similar to any candidate."""
    if k <= 0:
        return []
    ids, matrix = _chosen_item_matrix(graph)
    cand_units = [u for u in (_unit(graph.lgcn_item_embeddings[c]) for c in candidate_ids if c in graph.lgcn_item_embeddings) if u is not None]
    if not ids or not cand_units:
        return []
    sims = matrix @ np.stack(cand_units).T
    best = sims.max(axis=1)
    order = sorted(range(len(ids)), key=lambda i: (-float(best[i]), ids[i]))
    out: List[GraphRetrievedLesson] = []
    for i in order:
        lesson = graph.lessons[ids[i]]
        if ids[i] in exclude_memory_ids or str(lesson.source_user_id) == str(user_id):
            continue
        out.append(GraphRetrievedLesson(
            lesson=lesson,
            score=float(best[i]),
            sources=["candidate_item", "consensus_verified", "memory_pool", "candidate_conditioned"],
            paths=[f"user:{user_id}->candidate_conditioned:sim={float(best[i]):.3f}->memory:{ids[i]}"],
            matched_evidence_terms=[],
        ))
        if len(out) >= k:
            break
    return out


def similar_user_profiles(
    graph: MemoryGraphIndex,
    user_profiles: Dict[str, UserMemoryProfile],
    user_id: str,
    k: int,
    max_chars: int = 240,
) -> List[str]:
    """Profile sentences of the k most similar users by LightGCN embedding."""
    if k <= 0:
        return []
    query = graph._lgcn_user_vec_only(str(user_id))
    if query is None:
        return []
    sims = []
    for other in user_profiles:
        if other == str(user_id):
            continue
        vec = graph._lgcn_user_vec_only(other)
        if vec is not None:
            sims.append((float(np.dot(vec, query)), other))
    sims.sort(key=lambda x: (-x[0], x[1]))
    lines = []
    for _, other in sims:
        text = " ".join(str(user_profiles[other].profile or "").split())
        if text:
            lines.append(text[:max_chars])
        if len(lines) >= k:
            break
    return lines
