#!/usr/bin/env python3
"""
Build the FMRec failure memory (paper Section 3.2) from the TRAINING split only.

For each user and each of --num_trials trials:
    positive i+  = an item sampled (seeded) from the user's training history
    history H_u  = the training history with that one occurrence of i+ removed (order preserved)
    negative i-  = a catalogue item sampled (seeded), excluding every item of the user
                   in train, validation or test
    the pair is shown to the LLM ranker in a seeded random order together with H_u.
If the LLM picks i-, the trial is a failure and the LLM reflects on it into ONE lesson
(a factual statement of the case plus a short rule about item attributes). A user therefore
has at most --num_trials lessons. No validation/test item and no user profile is used.

Output (in --output_dir):
    memory.json        the failure memory read by retrieve_fmrec_lessons.py / llmrank_fmrec_history.py
    summary.json       lesson and LLM-usage statistics
The users are independent, so the work is split into --num_shards parallel processes and merged.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine_utils import (  # noqa: E402
    add_llm_args, engine_dataset_name, engine_env, run_engine,
)


def merge_memory_shards(shard_files, out_path):
    lessons, profiles, meta = {}, {}, {}
    for path in shard_files:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        for lesson in payload.get("graph", {}).get("lessons", []):
            lessons[lesson["memory_id"]] = lesson
        profiles.update(payload.get("user_profiles", {}))
        meta = payload.get("training_metadata", meta)
    merged = {
        "model": "FMRec",
        "merged_at": datetime.now().isoformat(),
        "graph": {"lessons": list(lessons.values())},
        "user_profiles": profiles,
        "training_metadata": meta,
        "merge_stats": {"num_input_files": len(shard_files), "num_lessons": len(lessons)},
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False)
    return merged["merge_stats"]


def build(args) -> None:
    dataset = engine_dataset_name(args.domain)
    out_dir = os.path.abspath(args.output_dir)
    shard_dir = os.path.join(out_dir, "shards")
    os.makedirs(shard_dir, exist_ok=True)
    env = engine_env(args, args.data_root, os.path.join(out_dir, "engine"), shard_dir, args.seed)

    procs, shard_files = [], []
    for k in range(args.num_shards):
        shard_file = os.path.join(shard_dir, f"memory_shard{k}of{args.num_shards}.json")
        shard_files.append(shard_file)
        argv = [
            "--data_name", dataset,
            "--number_of_users", str(args.number_of_users),
            "--phase", "train_only", "--use_memory",
            "--failure_memory_protocol", "paper",
            "--memory_seed", str(args.seed),
            "--paper_num_trials", str(args.num_trials),
            "--max_positive_interactions", str(args.max_history_items),
            "--max_negative_candidates", "19",
            "--ranking_prompt_style", "compact_score",
            "--graph_retrieval_scope", "dense_lgcn_fmrec_pool",
            "--skip_user_clusters",
            "--memory_file", shard_file,
            "--user_shard_id", str(k), "--num_user_shards", str(args.num_shards),
            "--run_name_suffix", f"build_shard{k}",
        ] + args.engine_args
        procs.append(run_engine(argv, env, os.path.join(shard_dir, f"shard{k}.log"), wait=False))

    codes = [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f"Shard failures (exit codes {codes}); see {shard_dir}/shard*.log")

    stats = merge_memory_shards(shard_files, os.path.join(out_dir, "memory.json"))
    summary = {
        "domain": args.domain, "seed": args.seed, "num_trials": args.num_trials,
        "number_of_users": args.number_of_users, "protocol": "paper", **stats,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", default="software", choices=["video_games", "software", "prime_pantry"])
    p.add_argument("--data_root", default="data")
    p.add_argument("--output_dir", default=None, help="default: results/<domain>/memory_s<seed>")
    p.add_argument("--seed", type=int, default=2027, help="Seed of the pairwise sampling and pair order.")
    p.add_argument("--num_trials", type=int, default=5, help="Pairwise trials per user (at most one lesson each).")
    p.add_argument("--number_of_users", type=int, default=1000)
    p.add_argument("--max_history_items", type=int, default=5, help="Most recent history items shown to the LLM.")
    p.add_argument("--num_shards", type=int, default=8, help="Parallel worker processes.")
    add_llm_args(p)
    args, extra = p.parse_known_args()
    args.engine_args = extra
    if args.output_dir is None:
        args.output_dir = f"results/{args.domain}/memory_s{args.seed}"
    return args


if __name__ == "__main__":
    build(parse_args())
