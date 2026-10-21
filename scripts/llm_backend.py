#!/usr/bin/env python3
"""
LLM backends shared by the FMRec scripts.

Both backends expose the same interface:
    generate_batch(prompts, max_new_tokens) -> List[str]
    stats() -> Dict[str, Any]

- UnslothBatchLLM: local Unsloth model (original FMRec setup).
- OpenAIBatchLLM:  any OpenAI-compatible chat endpoint, e.g. a local vLLM server
                   (`vllm serve google/gemma-3-4b-it --port 8000`). Requests in a
                   batch are sent concurrently; decoding is greedy (temperature 0).
"""

import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List


class UnslothBatchLLM:
    def __init__(
        self,
        model_name: str,
        max_seq_length: int,
        load_in_4bit: bool,
    ):
        import torch
        from unsloth import FastModel

        self.torch = torch
        print(f"Loading model once: {model_name}")

        self.model, self.processor = FastModel.from_pretrained(
            model_name=model_name,
            max_seq_length=max_seq_length,
            load_in_4bit=load_in_4bit,
        )
        FastModel.for_inference(self.model)

        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self.tokenizer.padding_side = "left"
        try:
            self.tokenizer.truncation_side = "left"
        except Exception:
            pass
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.max_seq_length = int(max_seq_length)
        self.calls = 0
        self.examples = 0
        self.seconds = 0.0

    def generate_batch(self, prompts: List[str], max_new_tokens: int) -> List[str]:
        torch = self.torch
        texts = [
            self.processor.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in prompts
        ]
        inp = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_seq_length,
        )
        inp = {k: v.to(self.model.device) for k, v in inp.items()}
        width = int(inp["input_ids"].shape[1])

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        self.calls += 1
        self.examples += len(prompts)
        self.seconds += time.perf_counter() - start
        return [
            self.tokenizer.decode(row[width:], skip_special_tokens=True).strip()
            for row in out
        ]

    def stats(self) -> Dict[str, Any]:
        return {
            "backend": "unsloth",
            "generate_calls": self.calls,
            "examples": self.examples,
            "seconds": self.seconds,
            "examples_per_second": self.examples / self.seconds if self.seconds else 0.0,
        }


class OpenAIBatchLLM:
    def __init__(
        self,
        model_name: str,
        api_base: str,
        api_key: str = "EMPTY",
        concurrency: int = 16,
        seed: int = 0,
        timeout: int = 600,
        max_retries: int = 3,
    ):
        self.model_name = model_name
        self.url = api_base.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.concurrency = max(1, int(concurrency))
        self.seed = int(seed)
        self.timeout = timeout
        self.max_retries = max_retries
        self.calls = 0
        self.examples = 0
        self.seconds = 0.0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.errors = 0
        print(f"Using OpenAI-compatible endpoint {self.url} (model={model_name})")

    def _one(self, prompt: str, max_new_tokens: int) -> str:
        body = json.dumps({
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": int(max_new_tokens),
            "seed": self.seed,
        }).encode("utf-8")
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        for attempt in range(self.max_retries):
            try:
                req = urllib.request.Request(self.url, data=body, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    out = json.loads(resp.read().decode("utf-8"))
                usage = out.get("usage") or {}
                self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                self.completion_tokens += int(usage.get("completion_tokens") or 0)
                return str(out["choices"][0]["message"]["content"] or "").strip()
            except Exception:
                if attempt == self.max_retries - 1:
                    self.errors += 1
                    return ""
                time.sleep(2 ** attempt)
        return ""

    def generate_batch(self, prompts: List[str], max_new_tokens: int) -> List[str]:
        start = time.perf_counter()
        with ThreadPoolExecutor(self.concurrency) as pool:
            outputs = list(pool.map(lambda p: self._one(p, max_new_tokens), prompts))
        self.calls += len(prompts)
        self.examples += len(prompts)
        self.seconds += time.perf_counter() - start
        return outputs

    def stats(self) -> Dict[str, Any]:
        return {
            "backend": "openai_compatible",
            "model": self.model_name,
            "generate_calls": self.calls,
            "examples": self.examples,
            "seconds": self.seconds,
            "examples_per_second": self.examples / self.seconds if self.seconds else 0.0,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "errors": self.errors,
        }


def add_llm_args(p) -> None:
    """CLI options shared by every script that calls the LLM."""
    p.add_argument("--llm_backend", choices=["openai", "unsloth"], default="openai",
                   help="openai = OpenAI-compatible endpoint such as a local vLLM server.")
    p.add_argument("--model_name", default="google/gemma-3-4b-it")
    p.add_argument("--api_base", default=os.getenv("FMREC_API_BASE", "http://127.0.0.1:8000/v1"))
    p.add_argument("--api_key", default=os.getenv("FMREC_API_KEY", "EMPTY"))
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--max_seq_length", type=int, default=8192, help="Unsloth only.")
    p.add_argument("--load_in_4bit", action="store_true", default=False, help="Unsloth only.")


def make_llm(args):
    if args.llm_backend == "unsloth":
        return UnslothBatchLLM(args.model_name, args.max_seq_length, args.load_in_4bit)
    return OpenAIBatchLLM(
        model_name=args.model_name,
        api_base=args.api_base,
        api_key=args.api_key,
        concurrency=args.concurrency,
        seed=getattr(args, "seed", 0),
    )
