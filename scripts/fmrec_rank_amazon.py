#!/usr/bin/env python3
"""
Amazon-2018 FMRec ranking (copy of release-ecir2027 scripts/llmrank_fmrec_history.py, run by scripts/fmrec_eval.pbs).
FMRec test-time pipeline (paper Sections 3.3-3.4): retrieval, decision-aware selection, ranking.

For each test user the engine (fmrec/) does, in this order:
    1) retrieval: the user's own lessons + the lessons of the top-K LightGCN neighbours form the
       candidate failure pool (at most --pool_size lessons);
    2) selection (--selector llm): an LLM selector keeps at most L = --max_lesson_facts lessons
       that apply to the user's history and the 20 current candidates (Eq. 8);
    3) ranking: the LLM scores the 20 candidates given the user's history and the selected lessons,
       listed as the user's own lessons (R_self) and similar users' lessons (R_nbr) (Eq. 9).
The failure memory is read-only: nothing is written back at test time.

Variants:
    --selector random          Table 4 "without selector": L lessons sampled uniformly from the pool
    --no_memory                memory-free LLM ranker (Fig. 5 reference)
    --top_k_neighbors 0        Personal Only (Fig. 3)
    --scope dense_lgcn_fmrec_pool_random / ..._random_noself   random users (Fig. 3)
    --top_k_neighbors K --max_lesson_facts L                    sensitivity (Fig. 4)

Output (in --output_dir): summary.json (Hit/NDCG@k, lesson statistics, LLM usage) and
engine/<dataset>/*.json with every user's candidates, ranking and selected lessons.
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine_utils import (  # noqa: E402
    add_llm_args, engine_dataset_name, engine_env, find_summary, print_metrics, run_engine,
)


def rank(args) -> None:
    dataset = engine_dataset_name(args.domain)
    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    env = engine_env(args, args.data_root, os.path.join(out_dir, "engine"), os.path.join(out_dir, "engine"), args.seed)

    argv = [
        "--data_name", dataset,
        "--number_of_users", str(args.max_users or args.number_of_users),
        "--phase", "eval_only", "--eval_split", args.eval_split, "--eval_workers", str(args.workers),
        "--max_positive_interactions", str(args.max_history_items),
        "--max_negative_candidates", "19",
        "--candidate_negative_mode", "candidate_hard",
        "--ranking_prompt_style", "compact_score",
        "--max_iterations", "1", "--graph_memory_k", "3", "--min_evidence_terms", "1",
        "--max_memory_fact_words", "55", "--memory_token_budget", "420",
        "--disable_user_profile_in_eval_prompt",
    ]
    if args.no_memory:
        argv += ["--no_use_memory"]
    else:
        memory_file = args.memory_file or f"results/{args.domain}/memory_s{args.seed}/memory.json"
        embeddings = args.lightgcn_embeddings or f"results/{args.domain}/lightgcn_s{args.seed}.json"
        argv += [
            "--use_memory",
            "--memory_file", os.path.abspath(memory_file),
            "--lightgcn_embeddings_json", os.path.abspath(embeddings),
            "--graph_retrieval_scope", args.scope,
            "--fmrec_top_k_neighbors", str(args.top_k_neighbors),
            "--memory_selector", args.selector,
            "--memory_selector_top_k", str(args.max_lesson_facts),
            "--memory_selector_top_m", str(args.pool_size),
            "--memory_selector_min_relevance", str(args.selector_min_relevance),
            "--memory_selector_neutral_cross",
            "--max_memory_facts", str(args.max_lesson_facts),
            "--lesson_render", "rule_first", "--split_lessons_by_source",
            "--selection_seed", str(args.seed),
        ]
    argv += ["--run_name_suffix", args.run_name or "fmrec"] + args.engine_args

    run_engine(argv, env, os.path.join(out_dir, "run.log"))

    summary = find_summary(os.path.join(out_dir, "engine", dataset))
    if summary is None:
        raise SystemExit(f"No summary written; see {out_dir}/run.log")
    shutil.copyfile(summary, os.path.join(out_dir, "summary.json"))
    print_metrics(os.path.join(out_dir, "summary.json"))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", default="software", choices=["video_games", "software", "prime_pantry"])
    p.add_argument("--data_root", default="data")
    p.add_argument("--memory_file", default=None, help="default: results/<domain>/memory_s<seed>/memory.json")
    p.add_argument("--lightgcn_embeddings", default=None, help="default: results/<domain>/lightgcn_s<seed>.json")
    p.add_argument("--output_dir", default=None, help="default: results/<domain>/fmrec_s<seed>")
    p.add_argument("--seed", type=int, default=2027, help="Decoding seed and seed of the random controls.")
    p.add_argument("--eval_split", default="test", choices=["val", "test"])
    p.add_argument("--number_of_users", type=int, default=1000)
    p.add_argument("--max_users", type=int, default=None, help="Smoke test: only the first N users.")
    p.add_argument("--workers", type=int, default=8, help="Parallel users (each user is independent).")
    p.add_argument("--scope", default="dense_lgcn_fmrec_pool",
                   choices=["dense_lgcn_fmrec_pool", "dense_lgcn_fmrec_pool_random", "dense_lgcn_fmrec_pool_random_noself"])
    p.add_argument("--top_k_neighbors", type=int, default=4, help="K similar users.")
    p.add_argument("--pool_size", type=int, default=20, help="Upper bound on the candidate failure pool.")
    p.add_argument("--selector", default="llm", choices=["llm", "random", "none"],
                   help="llm = FMRec selector; random = L lessons sampled uniformly; none = first L of the pool.")
    p.add_argument("--max_lesson_facts", type=int, default=3, help="L, lessons in the ranking prompt.")
    p.add_argument("--selector_min_relevance", type=float, default=0.60)
    p.add_argument("--max_history_items", type=int, default=5, help="Most recent training items in the prompts.")
    p.add_argument("--no_memory", action="store_true", help="Memory-free ranker.")
    p.add_argument("--run_name", default=None)
    add_llm_args(p)
    args, extra = p.parse_known_args()
    args.engine_args = extra
    if args.output_dir is None:
        args.output_dir = f"results/{args.domain}/fmrec_s{args.seed}"
    return args


if __name__ == "__main__":
    rank(parse_args())
