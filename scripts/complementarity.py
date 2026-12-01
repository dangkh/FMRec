#!/usr/bin/env python3
"""Per-user complementarity of two rankers on the same users and candidates.

Typical use: Semantic CF vs native LLM (FMRec --no_memory) and Semantic CF vs FMRec.

  python scripts/complementarity.py \
      --base semcf=results/semantic_cf_bge/software/semcf_s2027.per_user.jsonl \
      --run nomem=results/repro/software/seed2027/nomem \
      --run fmrec=results/repro/software/seed2027/fmrec \
      --out results/complementarity/software_s2027

Accepted per-user files (a directory is searched for the newest one):
  * semantic_cf.py / cf_eval.py  <method>_s<seed>.per_user.jsonl  (user_id, ranked, ground_truth[, target_cold])
  * the FMRec engine (release-ecir2027) <run_name>.json under <output_dir>/engine/...
    (list of {user_id, candidate_item_ids, reranked_item_ids, ground_truth_item_ids})
  * llmrank_fmrec_history.py (master) per_user_results.jsonl, if it has user_id + a ranked list + target.

For every pair (base, run) on the users both files contain, the report gives
  - both metrics (Hit@1/3/5, NDCG@3/5, MRR) on the common users;
  - per-user wins / ties / losses on the rank of the target, and a paired test on per-user NDCG@5
    (Wilcoxon signed-rank if scipy is installed, sign test otherwise) + paired bootstrap 95% CI of the gain;
  - hit overlap at k=1/3/5: both, only base, only run, neither  (the "only" cells measure complementarity);
  - oracle: per-user best rank of the two (upper bound of any combination);
  - rank fusion: Borda (sum of the two positions, ties -> run), a combination with no tuning on test;
  - the same split by cold / warm target when the base file has target_cold.
"""

import argparse
import glob
import json
import math
import os
import random
from typing import Dict, List, Optional, Tuple

KS = (1, 3, 5)


# ------------------------------------------------------------------------------------------ loading
def _norm(x) -> str:
    return str(x)


def _rows_from_obj(obj) -> List[dict]:
    if isinstance(obj, dict):
        for key in ("users", "results", "rows"):
            if isinstance(obj.get(key), list):
                return obj[key]
        if isinstance(obj.get("users"), dict):
            return [dict(v, user_id=k) for k, v in obj["users"].items()]
        return []
    return obj if isinstance(obj, list) else []


def _read_any(path: str) -> List[dict]:
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    with open(path, encoding="utf-8") as f:
        return _rows_from_obj(json.load(f))


def _find_file(path: str) -> str:
    if os.path.isfile(path):
        return path
    pats = ["**/*.per_user.jsonl", "**/per_user_results.jsonl", "**/engine/**/*.json", "**/*.json"]
    for pat in pats:
        cands = [p for p in glob.glob(os.path.join(path, pat), recursive=True)
                 if not p.endswith("summary.json") and "warmup" not in p and "job_info" not in p]
        good = []
        for p in cands:
            try:
                if parse_rows(_read_any(p)):
                    good.append(p)
            except Exception:
                pass
        if good:
            return max(good, key=os.path.getmtime)
    raise FileNotFoundError(f"no per-user ranking file found under {path}")


def parse_rows(rows: List[dict]) -> Dict[str, dict]:
    """-> {user_id: {"rank": 0-based position of the target, "cands": set, "cold": bool|None}}"""
    out = {}
    for r in rows:
        if not isinstance(r, dict) or "user_id" not in r:
            continue
        ranked = (r.get("ranked") or r.get("reranked_item_ids") or r.get("ranked_item_ids")
                  or r.get("predictions") or r.get("ranking"))
        gt = r.get("ground_truth") or r.get("ground_truth_item_ids") or r.get("target")
        if ranked is None or gt is None:
            continue
        if isinstance(ranked[0], dict):
            ranked = [x.get("id", x.get("item_id")) for x in ranked]
        ranked = [_norm(x) for x in ranked]
        gt = [_norm(x) for x in (gt if isinstance(gt, list) else [gt])]
        cands = r.get("candidate_item_ids") or r.get("candidates") or ranked
        pos = [ranked.index(g) for g in gt if g in ranked]
        rank = min(pos) if pos else len(ranked)  # target missing from the output = ranked last
        out[_norm(r["user_id"])] = {"rank": rank, "n": len(cands), "ranked": ranked, "gt": gt, "cands": frozenset(_norm(c) for c in cands),
                                    "cold": r.get("target_cold", r.get("test_item_cold"))}
    return out


def load(spec: str) -> Tuple[str, str, Dict[str, dict]]:
    name, path = spec.split("=", 1) if "=" in spec else (os.path.basename(spec.rstrip("/")), spec)
    f = _find_file(path)
    rows = parse_rows(_read_any(f))
    print(f"{name}: {len(rows)} users from {f}")
    return name, f, rows


# ------------------------------------------------------------------------------------------ metrics
def ndcg(rank: int, k: int) -> float:
    return 1.0 / math.log2(rank + 2) if rank < k else 0.0


def metric_row(ranks: List[int]) -> Dict[str, float]:
    n = max(1, len(ranks))
    m = {f"H@{k}": sum(r < k for r in ranks) / n for k in KS}
    m.update({f"N@{k}": sum(ndcg(r, k) for r in ranks) / n for k in (3, 5)})
    m["MRR"] = sum(1.0 / (r + 1) for r in ranks) / n
    return m


def paired_test(a: List[float], b: List[float]) -> Dict[str, float]:
    diff = [y - x for x, y in zip(a, b)]
    out = {"mean_gain": sum(diff) / max(1, len(diff))}
    try:
        from scipy.stats import wilcoxon
        nz = [d for d in diff if d != 0]
        out["wilcoxon_p"] = float(wilcoxon(nz).pvalue) if len(nz) > 10 else float("nan")
    except Exception:
        pos, neg = sum(d > 0 for d in diff), sum(d < 0 for d in diff)
        n, k = pos + neg, min(pos, neg)
        # two-sided exact sign test
        p = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n) * 2 if n else 1.0
        out["sign_test_p"] = min(1.0, p)
    rng = random.Random(0)
    boots = []
    for _ in range(2000):
        s = [diff[rng.randrange(len(diff))] for _ in diff]
        boots.append(sum(s) / len(s))
    boots.sort()
    out["ci95"] = (boots[49], boots[1949])
    return out


def borda_rank(a: dict, b: dict) -> int:
    """Rank fusion without tuning: score = position in a + position in b (missing = last), ties -> order of b."""
    la, lb = a["ranked"], b["ranked"]
    pa = {x: i for i, x in enumerate(la)}
    pb = {x: i for i, x in enumerate(lb)}
    items = list(dict.fromkeys(lb + la))
    fused = sorted(items, key=lambda x: (pa.get(x, len(la)) + pb.get(x, len(lb)), pb.get(x, len(lb))))
    pos = [fused.index(g) for g in a["gt"] if g in fused]
    return min(pos) if pos else len(fused)


def compare(base: Dict[str, dict], run: Dict[str, dict], users: List[str]) -> dict:
    ra = [base[u]["rank"] for u in users]
    rb = [run[u]["rank"] for u in users]
    fused = [borda_rank(base[u], run[u]) for u in users]
    res = {
        "n_users": len(users),
        "base": metric_row(ra),
        "run": metric_row(rb),
        "oracle": metric_row([min(x, y) for x, y in zip(ra, rb)]),
        "fusion_borda": metric_row(fused),
        "rank_win_tie_loss": [sum(y < x for x, y in zip(ra, rb)), sum(y == x for x, y in zip(ra, rb)),
                              sum(y > x for x, y in zip(ra, rb))],
        "paired_ndcg5": paired_test([ndcg(x, 5) for x in ra], [ndcg(y, 5) for y in rb]),
        "hit_overlap": {},
    }
    for k in KS:
        both = sum(x < k and y < k for x, y in zip(ra, rb))
        ob = sum(x < k <= y for x, y in zip(ra, rb))
        orun = sum(y < k <= x for x, y in zip(ra, rb))
        res["hit_overlap"][f"@{k}"] = {"both": both, "only_base": ob, "only_run": orun,
                                       "neither": len(users) - both - ob - orun}
    return res


def fmt(name_a, name_b, r) -> str:
    keys = ["H@1", "H@3", "H@5", "N@3", "N@5", "MRR"]
    lines = [f"### {name_a} vs {name_b}  ({r['n_users']} users)", "",
             "| | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for lab, key in ((name_a, "base"), (name_b, "run"), ("oracle (best of two)", "oracle"),
                     ("fusion (Borda, no tuning)", "fusion_borda")):
        lines.append(f"| {lab} | " + " | ".join(f"{r[key][k]:.3f}" for k in keys) + " |")
    w, t, l = r["rank_win_tie_loss"]
    p = r["paired_ndcg5"]
    pv = p.get("wilcoxon_p", p.get("sign_test_p"))
    lines += ["", f"- {name_b} ranks the target higher / same / lower than {name_a}: **{w} / {t} / {l}** users",
              f"- N@5 gain of {name_b} over {name_a}: {p['mean_gain']:+.4f} "
              f"(95% CI {p['ci95'][0]:+.4f} .. {p['ci95'][1]:+.4f}, p = {pv:.3g})", "",
              "| hit | both | only " + name_a + " | only " + name_b + " | neither |", "|---|---|---|---|---|"]
    for k, v in r["hit_overlap"].items():
        lines.append(f"| H{k} | {v['both']} | {v['only_base']} | {v['only_run']} | {v['neither']} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True, help="name=path, e.g. semcf=results/.../semcf_s2027.per_user.jsonl")
    p.add_argument("--run", action="append", required=True, help="name=path (file or run directory), repeatable")
    p.add_argument("--out", default=None, help="writes <out>.json and <out>.md")
    args = p.parse_args()

    bname, bfile, base = load(args.base)
    report = {"base": {"name": bname, "file": bfile}, "pairs": {}}
    md = []
    for spec in args.run:
        rname, rfile, run = load(spec)
        users = sorted(set(base) & set(run))
        mism = [u for u in users if base[u]["cands"] != run[u]["cands"]]
        if mism:
            print(f"WARNING {rname}: {len(mism)} common users have a different candidate set; they are excluded")
            users = [u for u in users if u not in set(mism)]
        print(f"{bname} vs {rname}: {len(users)} common users (base {len(base)}, run {len(run)})")
        res = {"file": rfile, "all": compare(base, run, users), "candidate_mismatch": len(mism)}
        md.append(fmt(bname, rname, res["all"]))
        if all(base[u]["cold"] is not None for u in users):
            for part, flag in (("cold", True), ("warm", False)):
                sub = [u for u in users if bool(base[u]["cold"]) == flag]
                if sub:
                    res[part] = compare(base, run, sub)
                    md.append(fmt(bname, rname, res[part]).replace("###", f"#### [{part} target]", 1))
        report["pairs"][rname] = res
    text = "\n\n".join(md)
    print("\n" + text)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out + ".json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=list)
        with open(args.out + ".md", "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"\nwrote {args.out}.json / .md")


if __name__ == "__main__":
    main()
