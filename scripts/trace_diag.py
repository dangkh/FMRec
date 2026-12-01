#!/usr/bin/env python3
"""Why does one FMRec run rank worse than another? Reads the engine traces of each run and compares, per run:

  answer_chars   mean length of the ranking answer (long = model rambles / repeats)
  invalid        share of ranking calls whose scores failed validation (any attempt)
  retries        users that needed a second ranking attempt
  distinct       mean number of distinct scores over the 20 candidates (low = many ties)
  top_tie        share of users whose top score is shared by >= 2 candidates (order then = candidate order)
  facts          mean number of memory facts in the prompt; fact_words = mean words per fact
  prompt_chars   mean prompt length

Then, for every run vs the first one (paired on users): N@5 delta split by whether the prompt facts are
identical, and the most frequent facts among users the run made worse (a single bad lesson repeated
across many users shows up here).

Usage:
  python scripts/trace_diag.py id=results/repro/full16_sel/none sem=results/semmem/software/sem \
      text=results/semmem/software/text [--show 3]
"""
import argparse
import glob
import json
import math
import os
from collections import Counter, defaultdict


def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    pass


def _find(run_dir, name):
    hits = glob.glob(os.path.join(run_dir, "**", "traces", "**", name), recursive=True)
    hits += glob.glob(os.path.join(run_dir, "**", "traces", name), recursive=True)
    return sorted(set(hits), key=os.path.getmtime)


def ndcg5(ranked, gt):
    for p, x in enumerate(ranked[:5]):
        if str(x) in gt:
            return 1.0 / math.log2(p + 2)
    return 0.0


def load_run(run_dir):
    calls = defaultdict(list)
    for f in _find(run_dir, "ranking_llm.jsonl"):
        for r in _jsonl(f):
            uid = str(r.get("user_id", ""))
            if uid:
                calls[uid].append(r)
    res = {}
    for f in _find(run_dir, "ranking_result.jsonl"):
        for r in _jsonl(f):
            if r.get("use_memory", True) is False and len(res) and str(r.get("user_id")) in res:
                continue
            res[str(r["user_id"])] = r
    return calls, res


def summarize(name, calls, res, show):
    users = sorted(set(calls) & set(res))
    ans, inv, retry, distinct, toptie, facts, fwords, pchars = [], 0, 0, [], 0, [], [], []
    n_calls = 0
    for u in users:
        rows = calls[u]
        n_calls += len(rows)
        retry += len(rows) > 1
        for r in rows:
            ans.append(len(str(r.get("answer") or "")))
            pchars.append(len(str(r.get("prompt") or "")))
            if not (r.get("score_validation") or {}).get("is_valid", True):
                inv += 1
        last = rows[-1]
        sc = [s.get("score") for s in (last.get("parsed") or {}).get("scores", []) if isinstance(s, dict)]
        sc = [float(x) for x in sc if isinstance(x, (int, float)) or str(x).replace(".", "", 1).isdigit()]
        if sc:
            distinct.append(len(set(sc)))
            toptie += sum(1 for x in sc if x == max(sc)) >= 2
        fl = last.get("memory_facts") or []
        facts.append(len(fl))
        fwords += [len(str(x).split()) for x in fl]
    n = max(len(users), 1)
    mean = lambda xs: sum(xs) / max(len(xs), 1)
    print(f"{name:6s} users={len(users)} calls={n_calls} answer_chars={mean(ans):.0f} invalid={inv / max(n_calls, 1):.3f} "
          f"retries={retry} distinct={mean(distinct):.1f} top_tie={toptie / n:.3f} facts={mean(facts):.2f} "
          f"fact_words={mean(fwords):.1f} prompt_chars={mean(pchars):.0f}")
    if show:
        longest = sorted(((len(str(calls[u][-1].get('answer') or '')), u) for u in users), reverse=True)[:show]
        for L, u in longest:
            a = str(calls[u][-1].get("answer") or "")
            print(f"   longest answer user={u} chars={L}: {a[:300]!r} ... {a[-200:]!r}")


def facts_of(calls, u):
    return tuple(str(x) for x in (calls[u][-1].get("memory_facts") or [])) if calls.get(u) else ()


def compare(bname, b, rname, r, top=8):
    bc, br = b
    rc, rr = r
    users = sorted(set(br) & set(rr) & set(bc) & set(rc))
    same, diff = [], []
    worse = Counter()
    for u in users:
        gt = {str(x) for x in (rr[u].get("ground_truth") or [])}
        d = ndcg5(rr[u].get("ranked_item_ids") or [], gt) - ndcg5(br[u].get("ranked_item_ids") or [], gt)
        (same if facts_of(bc, u) == facts_of(rc, u) else diff).append(d)
        if d < 0:
            for fct in facts_of(rc, u):
                worse[fct] += 1
    mean = lambda xs: sum(xs) / max(len(xs), 1)
    print(f"\n{rname} vs {bname}: users={len(users)}  same facts: n={len(same)} dN@5={mean(same):+.4f}   "
          f"different facts: n={len(diff)} dN@5={mean(diff):+.4f}")
    print(f"  most frequent facts among users {rname} made worse:")
    for fct, c in worse.most_common(top):
        print(f"    {c:4d}x  {fct[:160]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="name=run_dir (first = reference)")
    p.add_argument("--show", type=int, default=2)
    a = p.parse_args()
    loaded = []
    for spec in a.runs:
        name, d = spec.split("=", 1)
        calls, res = load_run(d)
        if not calls:
            print(f"{name}: no traces/ranking_llm.jsonl under {d}")
            continue
        summarize(name, calls, res, a.show)
        loaded.append((name, (calls, res)))
    for name, run in loaded[1:]:
        compare(loaded[0][0], loaded[0][1], name, run)


if __name__ == "__main__":
    main()
