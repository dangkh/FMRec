"""Shared helpers: run the FMRec engine (fmrec/cli.py) as a subprocess with the paper's settings."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent

# Directory names under data/ -> dataset names used inside the engine.
DOMAINS = {
    "video_games": "Video_Game",
    "software": "Software_1000u",
    "prime_pantry": "Prime_Pantry_1000u",
}


def engine_dataset_name(domain: str) -> str:
    if domain not in DOMAINS:
        raise SystemExit(f"Unknown --domain {domain!r}; choose one of {sorted(DOMAINS)}")
    return DOMAINS[domain]


def add_llm_args(parser) -> None:
    parser.add_argument("--api_base", default=os.getenv("FMREC_API_BASE", "http://127.0.0.1:8000/v1"),
                        help="OpenAI-compatible endpoint, e.g. a local vLLM server.")
    parser.add_argument("--model_name", default=os.getenv("FMREC_MODEL_NAME", "gemma-3-4b-it"),
                        help="Served model name of the endpoint.")


def engine_env(args, data_root: str, eval_root: str, memory_root: str, seed: int) -> Dict[str, str]:
    """Environment of the original experiments (temperature 0, seeded decoding, fixed hash seed)."""
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", ""),
        "PYTHONHASHSEED": "0",
        "PYTHONUNBUFFERED": "1",
        "MEMCF_TEMPERATURE": "0.0",
        "MEMCF_LLM_SEED": str(seed),
        "MEMCF_DISABLE_LOCAL_EMBEDDING": "1",
        "MEMCF_DATA_ROOT": os.path.abspath(data_root),
        "MEMCF_EVAL_ROOT": os.path.abspath(eval_root),
        "MEMCF_MEMORY_ROOT": os.path.abspath(memory_root),
        "chat_api_base": args.api_base,
        "api_base": args.api_base,
        "chat_model_name": args.model_name,
    })
    return env


def run_engine(argv: List[str], env: Dict[str, str], log_path: Optional[str] = None,
               wait: bool = True) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "fmrec"] + argv
    out = open(log_path, "w") if log_path else None
    proc = subprocess.Popen(cmd, env=env, cwd=str(REPO_ROOT), stdout=out or None,
                            stderr=subprocess.STDOUT if out else None)
    if wait:
        code = proc.wait()
        if out:
            out.close()
        if code != 0:
            raise SystemExit(f"fmrec exited with code {code} (log: {log_path})")
    return proc


def find_summary(eval_dir: str) -> Optional[str]:
    """The engine writes <run_name>.summary.json; return the newest one in eval_dir."""
    files = sorted(Path(eval_dir).glob("*.summary.json"), key=lambda p: p.stat().st_mtime)
    return str(files[-1]) if files else None


def print_metrics(summary_path: str) -> None:
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    metrics = summary.get("metrics", {})
    print("\nMetrics")
    for k in (1, 3, 5):
        if f"hit@{k}" in metrics:
            print(f"  H@{k}: {metrics[f'hit@{k}']:.4f}   N@{k}: {metrics[f'ndcg@{k}']:.4f}")
    print(f"  summary: {summary_path}")
