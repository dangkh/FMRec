#!/usr/bin/env python3
"""Quick health check of FMRec runs: metrics + everything that silently lowers them.

Usage: python scripts/diag_summary.py results/repro/*/seed2027/*/summary.json
"""
import json
import sys


def show(path):
    s = json.load(open(path))
    m, b = s.get("metrics", {}), s.get("baseline_metrics", {}) or {}
    u, d = s.get("llm_usage", {}), s.get("memory_diagnostics", {})
    users = d.get("eval_users_with_memory_retrieval") or d.get("rank_score_calls") or 0
    print(f"== {path}")
    print("  metrics  " + "  ".join(f"{k}={m.get(k, 0):.4f}" for k in ("hit@1", "ndcg@3", "ndcg@5")))
    if any(v is not None for v in b.values()):
        print("  baseline " + "  ".join(f"{k}={(b.get(k) or 0):.4f}" for k in ("hit@1", "ndcg@3", "ndcg@5")))
    print(f"  llm calls={u.get('calls')} errors={u.get('errors')}")
    for t, v in (u.get("by_call_type") or {}).items():
        c = max(1, v.get("calls", 0))
        print(f"    {t:22s} calls={v.get('calls'):5d} avg_prompt_tok={v.get('prompt_tokens', 0) / c:7.0f} "
              f"avg_completion_tok={v.get('completion_tokens', 0) / c:6.0f} errors={v.get('errors')}")
    keys = ["rank_score_calls", "rank_valid_score_outputs", "rank_invalid_score_outputs", "rank_fallbacks",
            "memory_selector_calls", "memory_selector_errors", "memory_selector_fallbacks",
            "memory_selector_selected", "users_with_kept_memory", "no_harm_fallback_no_memory",
            "selected_memory_facts_total", "avg_retrieved_memories"]
    print("  " + "  ".join(f"{k}={d[k]:.2f}" if isinstance(d.get(k), float) else f"{k}={d.get(k)}"
                           for k in keys if k in d))
    if users:
        print(f"  -> invalid rank outputs {d.get('rank_invalid_score_outputs', 0) / users:.1%}, "
              f"rank fallbacks {d.get('rank_fallbacks', 0) / users:.1%}, "
              f"pool/user {d.get('selected_memory_facts_total', 0) / users:.2f}, "
              f"selected by selector/user {d.get('memory_selector_selected', 0) / users:.2f}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        try:
            show(p)
        except Exception as e:  # noqa: BLE001
            print(f"== {p}: {e}")
