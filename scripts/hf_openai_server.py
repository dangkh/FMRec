#!/usr/bin/env python3
"""
Minimal OpenAI-compatible chat server on top of Hugging Face transformers.

Fallback for machines without vLLM (e.g. the `Astar` env on iHPC): the FMRec engine only
calls POST /v1/chat/completions (and the PBS job polls GET /v1/models), so this server is
enough to run the release-ecir2027 scripts unchanged.

- Full-precision weights (bf16 by default), same as vLLM in the paper; NOT Unsloth 4-bit.
- Greedy decoding (temperature 0), honours max_tokens and repetition_penalty.
- Requests that arrive together are micro-batched (left padding) to use the GPU.
  Batched greedy decoding can differ from vLLM in rare tie cases; set --max_batch 1 for
  strictly one-request-at-a-time decoding.

Usage:
    python scripts/hf_openai_server.py --model /path/to/gemma-3-4b-it \
        --served_model_name gemma-3-4b-it --port 8000
"""

import argparse
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class Job:
    def __init__(self, messages, max_tokens, rep_penalty):
        self.messages = messages
        self.max_tokens = max_tokens
        self.rep_penalty = rep_penalty
        self.event = threading.Event()
        self.result = None
        self.error = None


class Engine:
    def __init__(self, args):
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
        self.tok = AutoTokenizer.from_pretrained(args.model)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        # One GPU only: device_map="auto" would spread the model over every visible GPU, including
        # GPUs used by other jobs on a shared node (CUDA OOM on device 1).
        kwargs = dict(torch_dtype=dtype, device_map={"": 0}, attn_implementation=args.attn)
        if args.quant in ("4bit", "8bit"):
            from transformers import BitsAndBytesConfig
            if args.quant == "4bit":
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=False)
            else:
                kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        self.model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
        self.model.eval()
        print(f"Loaded {args.model} dtype={args.dtype} quant={args.quant} attn={args.attn} "
              f"gpu_mem={torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
        self.max_len = args.max_model_len
        self.max_batch = max(1, args.max_batch)
        self.wait = args.batch_wait_ms / 1000.0
        self.q = queue.Queue()
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, job):
        self.q.put(job)
        job.event.wait()
        if job.error:
            raise job.error
        return job.result

    def _loop(self):
        while True:
            batch = [self.q.get()]
            deadline = time.time() + self.wait
            while len(batch) < self.max_batch:
                remaining = deadline - time.time()
                if remaining <= 0:
                    break
                try:
                    batch.append(self.q.get(timeout=remaining))
                except queue.Empty:
                    break
            # one generate call per (max_tokens, repetition_penalty) group
            groups = {}
            for job in batch:
                groups.setdefault((job.max_tokens, job.rep_penalty), []).append(job)
            for (max_tokens, rep), jobs in groups.items():
                try:
                    self._run_safe(jobs, max_tokens, rep)
                finally:
                    for job in jobs:
                        job.event.set()

    def _run_safe(self, jobs, max_tokens, rep):
        """Run a batch; on CUDA OOM split it in halves down to single requests."""
        try:
            self._run(jobs, max_tokens, rep)
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            if len(jobs) == 1:
                print(f"OOM on a single request ({exc})", flush=True)
                jobs[0].error = exc
                return
            mid = len(jobs) // 2
            print(f"OOM with batch {len(jobs)}, retrying as {mid}+{len(jobs) - mid}", flush=True)
            self._run_safe(jobs[:mid], max_tokens, rep)
            self._run_safe(jobs[mid:], max_tokens, rep)
        except Exception as exc:  # noqa: BLE001
            print(f"generation error: {exc!r}", flush=True)
            for job in jobs:
                job.error = exc

    @torch.inference_mode()
    def _run(self, jobs, max_tokens, rep):
        texts = [self.tok.apply_chat_template(j.messages, tokenize=False, add_generation_prompt=True) for j in jobs]
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        width = enc["input_ids"].shape[1]
        max_new = max(1, min(int(max_tokens), self.max_len - width))
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        out = self.model.generate(
            **enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
            repetition_penalty=rep, pad_token_id=self.tok.pad_token_id,
        )
        for i, job in enumerate(jobs):
            gen = out[i][width:]
            n_prompt = int(enc["attention_mask"][i].sum())
            n_gen = int((gen != self.tok.pad_token_id).sum())
            job.result = {
                "text": self.tok.decode(gen, skip_special_tokens=True).strip(),
                "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_gen, "total_tokens": n_prompt + n_gen},
            }


def make_handler(engine, served_name):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/").endswith("/models"):
                self._send(200, {"object": "list", "data": [{"id": served_name, "object": "model"}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self.path.rstrip("/").endswith("/chat/completions"):
                self._send(404, {"error": "not found"})
                return
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                msgs = req["messages"]
                # Gemma's template has no system role: fold it into the first user turn.
                if msgs and msgs[0]["role"] == "system":
                    sys_txt = msgs[0]["content"]
                    msgs = msgs[1:]
                    if msgs and msgs[0]["role"] == "user":
                        msgs = [{"role": "user", "content": sys_txt + "\n\n" + msgs[0]["content"]}] + msgs[1:]
                job = Job(msgs, int(req.get("max_tokens") or 512), float(req.get("repetition_penalty") or 1.0))
                res = engine.submit(job)
                self._send(200, {
                    "id": "chatcmpl-hf", "object": "chat.completion", "model": served_name,
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": res["text"]}}],
                    "usage": res["usage"],
                })
            except Exception as exc:  # noqa: BLE001
                self._send(500, {"error": str(exc)})

    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HF id or local path, e.g. google/gemma-3-4b-it")
    p.add_argument("--served_model_name", default="gemma-3-4b-it")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--max_model_len", type=int, default=16384)
    p.add_argument("--max_batch", type=int, default=8)
    p.add_argument("--batch_wait_ms", type=int, default=50)
    p.add_argument("--quant", default="none", choices=["none", "4bit", "8bit"],
                   help="bitsandbytes weight quantization (4bit nf4 keeps a 4B model at ~3 GB)")
    p.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    args = p.parse_args()
    engine = Engine(args)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine, args.served_model_name))
    print(f"Serving {args.model} as {args.served_model_name} on http://127.0.0.1:{args.port}/v1", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
