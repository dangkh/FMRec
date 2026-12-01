"""In-process LLM backend (no server, no HTTP), the way the master branch reranks.

Enabled by setting MEMCF_LOCAL_MODEL=<model path or HF id>. The engine evaluates users in
threads (--eval_workers); every thread calls generate() and this module micro-batches the
concurrent requests into one model.generate() call, like master's batched UnslothBatchLLM.

Environment:
    MEMCF_LOCAL_MODEL     model path / HF id (required to enable this backend)
    MEMCF_LOCAL_LOADER    unsloth (default, as master) | transformers
    MEMCF_LOCAL_4BIT      1 (default) loads 4-bit weights, 0 loads full precision
    MEMCF_LOCAL_DTYPE     auto (default: bf16 on Ampere+, fp16 on Turing for unsloth, fp32 for transformers) | bf16 | fp16 | fp32
    MEMCF_LOCAL_BATCH     max requests per generate() call (default 8)
    MEMCF_LOCAL_MAX_LEN   max sequence length (default 8192)
    MEMCF_LOCAL_WAIT_MS   how long to wait to fill a batch (default 50)
    MEMCF_LOCAL_MAX_CONSEC_ERR  abort the process after this many failures in a row (default 20)
    MEMCF_LOCAL_FIXED_SHAPE     1 = batch-invariant decoding (default 0). Which requests share a generate() call
                                depends on thread timing, and in bf16 a row's greedy output changes with the batch
                                size and padded width (different GEMM / attention shapes), so the same prompt gave a
                                different answer in every run. With this flag every call has the SAME shape:
                                exactly MEMCF_LOCAL_BATCH rows (filled with dummy rows) left-padded to
                                MEMCF_LOCAL_PAD_TO tokens, so a prompt's answer depends only on the prompt.
                                A prompt longer than PAD_TO runs alone, padded to the next multiple of 512.
    MEMCF_LOCAL_PAD_TO          fixed prompt width for MEMCF_LOCAL_FIXED_SHAPE (default 2560)
"""

import os
import queue
import threading
import time

_ENGINE = None
_ENGINE_LOCK = threading.Lock()


def enabled() -> bool:
    return bool(os.getenv("MEMCF_LOCAL_MODEL", "").strip())


def get_engine():
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            _ENGINE = LocalBatchLLM()
        return _ENGINE


class _Job:
    __slots__ = ("messages", "max_tokens", "rep", "event", "result", "error")

    def __init__(self, messages, max_tokens, rep):
        self.messages = messages
        self.max_tokens = max_tokens
        self.rep = rep
        self.event = threading.Event()
        self.result = None
        self.error = None


class LocalBatchLLM:
    def __init__(self):
        import torch
        self.torch = torch
        name = os.getenv("MEMCF_LOCAL_MODEL").strip()
        loader = os.getenv("MEMCF_LOCAL_LOADER", "unsloth").strip().lower()
        in_4bit = os.getenv("MEMCF_LOCAL_4BIT", "1").strip() != "0"
        self.max_len = int(os.getenv("MEMCF_LOCAL_MAX_LEN", "8192"))
        self.max_batch = max(1, int(os.getenv("MEMCF_LOCAL_BATCH", "8")))
        self.wait = int(os.getenv("MEMCF_LOCAL_WAIT_MS", "50")) / 1000.0
        self.fixed_shape = os.getenv("MEMCF_LOCAL_FIXED_SHAPE", "0").strip() == "1"
        self.pad_to = int(os.getenv("MEMCF_LOCAL_PAD_TO", "2560"))
        cc = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
        dtype_name = os.getenv("MEMCF_LOCAL_DTYPE", "auto").strip().lower()
        if dtype_name == "auto":
            if cc >= 8:
                dtype_name = "bf16"
            else:
                # Unsloth patches Gemma 3 for fp16 on pre-Ampere GPUs; plain transformers does not.
                dtype_name = "fp16" if loader == "unsloth" else "fp32"
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_name]
        print(f"[local_llm] loading {name} loader={loader} 4bit={in_4bit} dtype={dtype_name} "
              f"batch={self.max_batch} max_len={self.max_len} cc={cc} fixed_shape={self.fixed_shape} pad_to={self.pad_to}",
              flush=True)

        if loader == "unsloth":
            from unsloth import FastModel
            self.model, self.processor = FastModel.from_pretrained(
                model_name=name, max_seq_length=self.max_len, load_in_4bit=in_4bit, dtype=dtype)
            FastModel.for_inference(self.model)
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            kwargs = dict(torch_dtype=dtype, device_map={"": 0}, attn_implementation="sdpa")
            if in_4bit:
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
            self.model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
            self.processor = AutoTokenizer.from_pretrained(name)
        self.model.eval()
        self.tok = getattr(self.processor, "tokenizer", self.processor)
        self.tok.padding_side = "left"
        try:
            self.tok.truncation_side = "left"
        except Exception:  # noqa: BLE001
            pass
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        if torch.cuda.is_available():
            print(f"[local_llm] loaded, gpu_mem={torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
        self.consecutive_errors = 0
        self.q = queue.Queue()
        threading.Thread(target=self._loop, daemon=True).start()

    # ------------------------------------------------------------------ public
    def generate(self, system: str, prompt: str, max_new_tokens: int, repetition_penalty: float = 1.0):
        # Gemma has no system role: fold it into the user turn (what vLLM's chat template does too).
        content = f"{system}\n\n{prompt}" if system else prompt
        job = _Job([{"role": "user", "content": content}], int(max_new_tokens), float(repetition_penalty or 1.0))
        self.q.put(job)
        job.event.wait()
        if job.error is not None:
            with _ENGINE_LOCK:
                self.consecutive_errors += 1
                n = self.consecutive_errors
            if n >= int(os.getenv("MEMCF_LOCAL_MAX_CONSEC_ERR", "20")):
                # Fail fast: otherwise the engine keeps scoring fallbacks for hours.
                print(f"[local_llm] {n} consecutive generation errors, last: {job.error!r}; aborting", flush=True)
                os._exit(3)
            raise job.error
        self.consecutive_errors = 0
        return job.result

    # ---------------------------------------------------------------- internals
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
            groups = {}
            for job in batch:
                groups.setdefault((job.max_tokens, job.rep), []).append(job)
            for (max_tokens, rep), jobs in groups.items():
                try:
                    self._run_safe(jobs, max_tokens, rep)
                finally:
                    for job in jobs:
                        job.event.set()

    def _run_safe(self, jobs, max_tokens, rep):
        torch = self.torch
        try:
            self._run(jobs, max_tokens, rep)
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            if len(jobs) == 1:
                print(f"[local_llm] OOM on a single request: {exc}", flush=True)
                jobs[0].error = exc
                return
            mid = len(jobs) // 2
            print(f"[local_llm] OOM with batch {len(jobs)}, retrying as {mid}+{len(jobs) - mid}", flush=True)
            self._run_safe(jobs[:mid], max_tokens, rep)
            self._run_safe(jobs[mid:], max_tokens, rep)
        except Exception as exc:  # noqa: BLE001
            print(f"[local_llm] generation error: {exc!r}", flush=True)
            for job in jobs:
                job.error = exc

    def _run(self, jobs, max_tokens, rep):
        if self.fixed_shape:
            return self._run_fixed(jobs, max_tokens, rep)
        torch = self.torch
        texts = [self.processor.apply_chat_template(j.messages, tokenize=False, add_generation_prompt=True)
                 for j in jobs]
        enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True,
                       max_length=self.max_len, add_special_tokens=False)
        width = int(enc["input_ids"].shape[1])
        max_new = max(1, min(int(max_tokens), self.max_len - width))
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        with torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                      repetition_penalty=rep, pad_token_id=self.tok.pad_token_id)
        for i, job in enumerate(jobs):
            gen = out[i][width:]
            n_prompt = int(enc["attention_mask"][i].sum())
            n_gen = int((gen != self.tok.pad_token_id).sum())
            job.result = (self.tok.decode(gen, skip_special_tokens=True).strip(),
                          {"prompt_tokens": n_prompt, "completion_tokens": n_gen,
                           "total_tokens": n_prompt + n_gen})
        del out, enc

    def _run_fixed(self, jobs, max_tokens, rep):
        """Batch-invariant path: every generate() call has shape (max_batch, width), width fixed per prompt length
        class, so neither the other requests in the batch nor the thread timing can change a row's output."""
        torch = self.torch
        texts = [self.processor.apply_chat_template(j.messages, tokenize=False, add_generation_prompt=True)
                 for j in jobs]
        ids = [self.tok(t, add_special_tokens=False)["input_ids"] for t in texts]
        normal = [k for k, x in enumerate(ids) if len(x) <= self.pad_to]
        groups = [(normal, self.pad_to)] if normal else []
        for k, x in enumerate(ids):  # long prompts: alone, own fixed width (still one shape per prompt)
            if len(x) > self.pad_to:
                groups.append(([k], min(self.max_len - 1, -(-len(x) // 512) * 512)))
        pad = self.tok.pad_token_id
        for members, width in groups:
            rows = [ids[k][-width:] for k in members]
            n_real = len(rows)
            rows += [rows[0]] * (self.max_batch - n_real)  # dummy rows keep the batch shape fixed
            input_ids = torch.full((len(rows), width), pad, dtype=torch.long)
            mask = torch.zeros((len(rows), width), dtype=torch.long)
            for i, r in enumerate(rows):
                input_ids[i, width - len(r):] = torch.tensor(r, dtype=torch.long)
                mask[i, width - len(r):] = 1
            max_new = max(1, min(int(max_tokens), self.max_len - width))
            with torch.inference_mode():
                out = self.model.generate(input_ids=input_ids.to(self.model.device),
                                          attention_mask=mask.to(self.model.device),
                                          max_new_tokens=max_new, do_sample=False,
                                          repetition_penalty=rep, pad_token_id=pad)
            for i in range(n_real):
                job = jobs[members[i]]
                gen = out[i][width:]
                n_prompt = int(mask[i].sum())
                n_gen = int((gen != pad).sum())
                job.result = (self.tok.decode(gen, skip_special_tokens=True).strip(),
                              {"prompt_tokens": n_prompt, "completion_tokens": n_gen,
                               "total_tokens": n_prompt + n_gen})
            del out
