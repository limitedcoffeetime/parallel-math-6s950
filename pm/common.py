"""Shared helpers: benchmarks, Tinker sampling with on-disk cache, grading, cost accounting."""

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path

try:  # Tinker client: only needed for the tinker backend
    import tinker
    from tinker import types
except Exception:  # pragma: no cover
    tinker = types = None
from tinker_cookbook import renderers
from tinker_cookbook.recipes.math_rl.math_grading import extract_boxed, grade_answer
from tinker_cookbook.tokenizer_utils import get_tokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RUNS = ROOT / "runs"
CACHE = RUNS / "raw"

# Sampling backend. "tinker" (hosted, billed per token) or "vllm" (our own vLLM server on a cluster GPU,
# OpenAI-compatible, URL in PM_VLLM_URL). Cache keys don't include the backend, so samples already cached
# from Tinker are reused: same weights and same sampling parameters, so the same distribution.
BACKEND = os.environ.get("PM_BACKEND", "tinker")
VLLM_URL = os.environ.get("PM_VLLM_URL", "http://127.0.0.1:8000")

# $ per million tokens (Tinker models.json, 2026-11-03)
PRICES = {
    "Qwen/Qwen3-8B": {"prefill": 0.195, "sample": 0.60, "train": 0.44},
    "Qwen/Qwen3.5-9B": {"prefill": 0.30, "sample": 0.807, "train": 1.463},
    "Qwen/Qwen3.5-4B": {"prefill": 0.33, "sample": 1.005, "train": 0.737},
}
RENDERER = {"Qwen/Qwen3-8B": "qwen3", "Qwen/Qwen3.5-9B": "qwen3_5", "Qwen/Qwen3.5-4B": "qwen3_5"}

# Qwen3 recommended thinking-mode decoding
DEFAULT_SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20)
# Qwen3.5: model card thinking-mode setting (temp 1.0; Tinker has no presence_penalty). Pilot: 97% vs 90% at 0.6, 0% truncated
SAMPLING = {"Qwen/Qwen3-8B": DEFAULT_SAMPLING, "Qwen/Qwen3.5-9B": dict(temperature=1.0, top_p=0.95, top_k=20)}
# PM_CTX overrides the 9B context (default 65536, the limit of every run before Nov 17). The model card suggests
# 81,920: PM_CTX=81920 with the server's PM_MAXLEN=81920 gives a limit of 80,652 generated tokens. The sample cache
# is keyed by the limit, so runs at different limits never mix.
CTX = {"Qwen/Qwen3-8B": 32768, "Qwen/Qwen3.5-9B": int(os.environ.get("PM_CTX", 65536)), "Qwen/Qwen3.5-4B": 65536}
# file-name prefix per model: Qwen3-8B results keep their original names
FTAG = {"Qwen/Qwen3-8B": "", "Qwen/Qwen3.5-9B": "q35_"}

BOX_INSTR = "Please reason step by step, and put your final answer within \\boxed{}."


def load_bench(name: str) -> list[dict]:
    rows = json.load(open(DATA / f"{name}.json"))
    for r in rows:
        r["id"] = f"{name}/{r['problem_idx']}"
        r["answer"] = str(r["answer"])
    return rows


def grade(text: str, gt: str) -> tuple[str | None, bool]:
    try:
        ans = extract_boxed(text)
    except Exception:
        return None, False
    if ans is None:
        return None, False
    try:
        ok = grade_answer(ans, gt)
    except Exception:
        ok = False
    if not ok:
        try:
            from tinker_cookbook.recipes.math_rl.math_grading import grade_answer_math_verify

            ok = grade_answer_math_verify(ans, gt)
        except Exception:
            pass
    return ans, bool(ok)


def same(a: str | None, b: str | None) -> bool:
    """True if two extracted answers are the same value: string match, else the graders' equivalence (either way
    round). Used where there is no answer key, to compare the model's answers with each other."""
    if a is None or b is None:
        return False
    if a == b:
        return True
    for x, y in ((a, b), (b, a)):
        try:
            if grade_answer(x, y):
                return True
        except Exception:
            pass
    try:
        from tinker_cookbook.recipes.math_rl.math_grading import grade_answer_math_verify

        return bool(grade_answer_math_verify(a, b))
    except Exception:
        return False


class Ledger:
    """Append-only cost log (runs/ledger.jsonl), safe with several processes running at once.
    total() is this process's spend; ledger_total() sums the whole file."""

    path = RUNS / "ledger.jsonl"

    def __init__(self):
        self.local = 0.0

    def add(self, model, prefill, sample, tag):
        p = PRICES[model]
        # own GPUs cost nothing per token: logged with usd 0 so token counts still add up
        cost = 0.0 if BACKEND == "vllm" else prefill * p["prefill"] / 1e6 + sample * p["sample"] / 1e6
        self.local += cost
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps({"t": time.time(), "tag": tag, "model": model, "prefill": prefill,
                                "sample": sample, "usd": cost, "backend": BACKEND}) + "\n")

    def save(self):
        pass

    def total(self):
        return self.local


def ledger_total(by_tag=False):
    d = {}
    if Ledger.path.exists():
        for l in open(Ledger.path):
            e = json.loads(l)
            d[e["tag"]] = d.get(e["tag"], 0) + e["usd"]
    return d if by_tag else sum(d.values())


class Sampler:
    """Async chat sampler. Every (prompt, params, index) result is cached on disk, so reruns are free."""

    def __init__(self, model="Qwen/Qwen3-8B", max_concurrency=64, tag="misc", renderer_name=None, model_path=None):
        """model_path: a tinker:// sampler checkpoint (fine-tuned LoRA); billed at the base model's price."""
        self.model = model
        self.model_path = model_path
        self.tok = get_tokenizer(model)
        self.renderer = renderers.get_renderer(renderer_name or RENDERER[model], self.tok)
        if BACKEND == "vllm":
            import httpx

            self.client = httpx.AsyncClient(base_url=VLLM_URL, timeout=httpx.Timeout(None, connect=60))
            # a fine-tuned student is served as a LoRA adapter under its own name (vllm --lora-modules)
            self.vllm_model = model_path or model
        else:
            sc = tinker.ServiceClient()
            self.client = sc.create_sampling_client(model_path=model_path) if model_path else sc.create_sampling_client(base_model=model)
        self.sem = asyncio.Semaphore(max_concurrency)
        self.ledger = Ledger()
        self.tag = tag
        CACHE.mkdir(parents=True, exist_ok=True)

    def prompt_tokens(self, messages, prefill: str = "") -> list[int]:
        mi = self.renderer.build_generation_prompt(messages)
        toks = mi.to_ints()
        if prefill:
            toks = toks + self.tok.encode(prefill, add_special_tokens=False)
        return toks

    def _cache_file(self, toks, params, max_tokens, stop, key_extra):
        h = hashlib.sha256(
            json.dumps([self.model_path or self.model, toks, params, max_tokens, str(stop), key_extra]).encode()
        ).hexdigest()[:24]
        return CACHE / h[:2] / f"{h}.jsonl"

    def cached(self, messages, max_tokens, prefill="", key_extra="", **sp):
        """The samples already on disk for this exact chat() call, token ids included. Never samples."""
        toks = self.prompt_tokens(messages, prefill)
        params = {**SAMPLING.get(self.model, DEFAULT_SAMPLING), **sp}
        stop = self.renderer.get_stop_sequences()
        f = self._cache_file(toks, params, max_tokens, stop, key_extra)
        have = [json.loads(l) for l in open(f)] if f.exists() else []
        return toks, [x for x in have if self._valid(x, stop, max_tokens)]

    async def sample_tokens(self, toks: list[int], n: int, max_tokens: int, key_extra="", stop=None, **sp):
        """Sample n continuations of a raw token prompt. Returns list of dicts {text, tokens, n_tokens, finish}."""
        params = {**SAMPLING.get(self.model, DEFAULT_SAMPLING), **sp}
        stop = stop if stop is not None else self.renderer.get_stop_sequences()
        f = self._cache_file(toks, params, max_tokens, stop, key_extra)
        have = []
        if f.exists():
            have = [json.loads(l) for l in open(f)]
            good = [x for x in have if self._valid(x, stop, max_tokens)]
            if len(good) < len(have):
                print(f"cache: dropping {len(have) - len(good)} cut-off vLLM samples from {f.name}", flush=True)
                tmp = f.with_suffix(".tmp")
                with open(tmp, "w") as fh:
                    for x in good:
                        fh.write(json.dumps(x) + "\n")
                os.replace(tmp, f)
                have = good
        need = n - len(have)
        if need > 0:
            async with self.sem:
                for attempt in range(6):
                    try:
                        if BACKEND == "vllm":
                            seqs = await self._vllm_sample(toks, need, max_tokens, stop, params)
                        else:
                            res = await self.client.sample_async(
                                prompt=types.ModelInput.from_ints(toks),
                                num_samples=need,
                                sampling_params=types.SamplingParams(max_tokens=max_tokens, stop=stop, **params),
                            )
                            seqs = [list(s.tokens) for s in res.sequences]
                        break
                    except Exception as e:  # transient errors
                        if attempt == 5:
                            raise
                        await asyncio.sleep(5 * 2**attempt)
            new = []
            for st in seqs:
                text = self.tok.decode(st, skip_special_tokens=False)
                new.append(
                    {
                        "text": text,
                        "tokens": st,
                        "n_tokens": len(st),
                        "truncated": len(st) >= max_tokens,
                        "backend": BACKEND,
                    }
                )
            # billed: prompt prefill per sample request (count once per sample to be conservative) + sampled
            self.ledger.add(self.model, len(toks) * need, sum(x["n_tokens"] for x in new), self.tag)
            self.ledger.save()
            f.parent.mkdir(parents=True, exist_ok=True)
            with open(f, "a") as fh:
                for x in new:
                    fh.write(json.dumps(x) + "\n")
            have += new
        return have[:n]

    async def _vllm_sample(self, toks, n, max_tokens, stop, params):
        """One /v1/completions call on raw token ids; returns the sampled token ids of each sequence.
        Like Tinker, a sequence ends with its stop token included."""
        body = {"model": self.vllm_model, "prompt": toks, "n": n, "max_tokens": max_tokens,
                "skip_special_tokens": False, "return_token_ids": True, **params}
        if stop and all(isinstance(x, int) for x in stop):
            body["stop_token_ids"] = list(stop)
        elif stop:
            body["stop"] = list(stop)
            body["include_stop_str_in_output"] = True
        r = await self.client.post("/v1/completions", json=body)
        r.raise_for_status()
        choices = sorted(r.json()["choices"], key=lambda c: c["index"])
        # A server shutting down (job cancelled or preempted) answers in-flight requests with whatever it had so
        # far and finish_reason "abort". Never let those reach the cache as if they were finished samples.
        bad = [c.get("finish_reason") for c in choices if c.get("finish_reason") not in ("stop", "length")]
        if bad or len(choices) != n:
            raise RuntimeError(f"vLLM returned unfinished samples: {bad or len(choices)}")
        return [list(c["token_ids"]) for c in choices]

    def _valid(self, x, stop, max_tokens):
        """False for a vLLM sample that neither hit its token limit nor ended on a stop token: one cut off when the
        server shut down. These got cached before _vllm_sample checked finish_reason."""
        if x.get("backend") != "vllm" or x["n_tokens"] >= max_tokens:
            return True
        if not (stop and all(isinstance(t, int) for t in stop)):
            return True
        return bool(x["tokens"]) and x["tokens"][-1] in stop

    def strip_text(self, text: str) -> str:
        for t in ["<|im_end|>", "<|endoftext|>"]:
            text = text.replace(t, "")
        return text

    async def chat(self, messages, n=1, max_tokens=28000, prefill="", key_extra="", **sp):
        toks = self.prompt_tokens(messages, prefill)
        outs = await self.sample_tokens(toks, n, max_tokens, key_extra=key_extra, **sp)
        for o in outs:
            o["text"] = self.strip_text(o["text"])
            o["prompt_tokens"] = len(toks)
        return outs


def split_thinking(text: str) -> tuple[str, str]:
    """Returns (thinking, answer_part) for Qwen3 '<think>...</think>' outputs."""
    if "</think>" in text:
        a, b = text.split("</think>", 1)
        return a.replace("<think>", "").strip(), b.strip()
    return text.replace("<think>", "").strip(), ""
