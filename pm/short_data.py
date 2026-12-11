"""Thinking-budget distillation, step 1: build the student's training data (GPU job, base model served by vLLM).

The PI's three steps on the length axis: the model already solves these problems when it may think for ~20k tokens
(median). Spend compute once, offline, to turn each long solve into the short line of thought that would have been
enough, then train the model to think like that from the start (pm.train_lora) and measure accuracy at small token
budgets (pm.budget_eval, pm.budget_report).

For every problem in the old-AIME pool where the screen (pm.screen, 2 samples at 64k) has a correct, finished sample:
  source   the shorter such sample, read from the sample cache with the screen's own call (nothing is sampled);
  rewrite  one thinking-mode call that sees the problem and the whole source (its thinking and its write-up) and
           writes the reasoning again as the shortest complete line of thought (COMPRESS_TMPL);
  filter   kept only if the rewrite finished, its boxed answer equals the answer key, it is between --min_len and
           --max_len tokens and at most --max_share of its source, and it does not mention the text it came from.
           Sources longer than --max_source tokens are skipped: no room left in the context to rewrite them.

Training example = the usual problem prompt (ends in "<think>\n") followed by
    {rewrite}\n</think>\n\nFinal Answer: $\boxed{answer}$<|im_end|>
so the rewrite is the student's entire thinking and nothing but the answer comes after it: the same closing words
pm.budget_eval uses when it forces an answer at a cap. --n_probe kept problems are held out of training and become
the probe examples for pm.train_lora (loss on unseen problems, and the bf16-merge check).

Writes runs/short/{rewrites,train,probe}.jsonl and runs/short_data.json (counts and lengths). Exits non-zero if
fewer than --min_examples survive, so a training job chained after this one does not start on bad data.
Usage (GPU job): python -m pm.short_data          test: python -m pm.short_data --limit 40 --min_examples 0
"""

import argparse
import asyncio
import json
import random
import re
import sys

from pm.baseline import user_msg
from pm.common import CTX, DATA, ROOT, RUNS, Sampler, grade, split_thinking

MODEL = "Qwen/Qwen3.5-9B"
MAXTOK = CTX[MODEL] - 1268  # the screen's call
ANSWER_PREFIX = "\n\nFinal Answer: $\\boxed{"  # what follows </think>; shared with pm.budget_eval

COMPRESS_TMPL = """Below is a math problem and a long working-out of it that reaches the correct answer. The working-out wanders: it tries approaches that fail, restates things, and checks the same results several times.

Write the reasoning again as the shortest line of thought that still solves the problem: what a careful solver would think if they took the path that works, straight through, the first time.

- Use only the approach that leads to the answer. Leave out false starts, abandoned ideas, restatements of the problem and repeated verification.
- Carry out every calculation, case and count that the answer depends on, step by step, with the actual numbers. Do not skip a step by saying it can be checked or is well known.
- Write it as the solver's own first pass through the problem. Do not mention the working-out, this task, or that anything was shortened or left out.
- End with the final answer in \\boxed{{}}.

Problem:
{problem}

Working-out:
{thinking}

Write-up that followed the working-out:
{writeup}"""

META = re.compile(r"working-out|the working out (above|below|given)|original (solution|reasoning|working|approach)|"
                  r"\brewrit|\bshortened\b|(solution|reasoning|text|write-up) (above|provided|given)|"
                  r"(provided|given) (solution|reasoning|write-up)", re.I)


def completion_ids(s, rewrite, answer):
    """Token ids the student is trained to produce after the problem prompt."""
    end_think = s.tok.convert_tokens_to_ids("</think>")
    ids = s.tok.encode(rewrite + "\n</think>" + ANSWER_PREFIX + answer + "}$", add_special_tokens=False)
    assert ids.count(end_think) == 1, "the rewrite must hold exactly one </think>, the one we add"
    return ids + [s.renderer.get_stop_sequences()[0]]


async def main(a):
    s = Sampler(MODEL, tag="q35_short")
    s.sem = asyncio.Semaphore(a.concurrency)
    pool = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / a.pool)}
    screen = [json.loads(l) for l in open(ROOT / a.screen)]
    if a.limit:
        screen = screen[: a.limit]
    out = RUNS / a.out
    out.mkdir(exist_ok=True)
    why = {"no correct finished sample": 0, "source too long": 0, "source not in the cache": 0}
    jobs = []
    for r in screen:
        ok = [k for k, x in enumerate(r["samples"]) if x["correct"] and not x["truncated"]]
        if not ok:
            why["no correct finished sample"] += 1
            continue
        k = min(ok, key=lambda k: r["samples"][k]["n_tokens"])
        if r["samples"][k]["n_tokens"] > a.max_source:
            why["source too long"] += 1
            continue
        p = pool[r["id"]]
        toks, have = s.cached(user_msg(p["problem"]), MAXTOK)
        if len(have) <= k or have[k]["n_tokens"] != r["samples"][k]["n_tokens"]:
            why["source not in the cache"] += 1
            continue
        jobs.append((p, k, toks, have[k]))
    print(f"{len(screen)} screened problems -> {len(jobs)} to rewrite; skipped: {why}", flush=True)
    if why["source not in the cache"] > a.max_missing:
        sys.exit(f"{why['source not in the cache']} sources are missing from the sample cache: is this the cluster's cache?")

    fh = open(out / "rewrites.jsonl", "w")
    rows = []

    async def one(p, k, toks, src):
        thinking, writeup = split_thinking(s.strip_text(src["text"]))
        content = COMPRESS_TMPL.format(problem=p["problem"].strip(), thinking=thinking, writeup=writeup or "(none)")
        ptoks = s.prompt_tokens([{"role": "user", "content": content}])
        mt = min(a.max_new, CTX[MODEL] - len(ptoks) - 64)
        o = (await s.sample_tokens(ptoks, 1, mt, key_extra=a.key))[0]
        text = s.strip_text(o["text"])
        _, rewrite = split_thinking(text)
        ans, right = grade(rewrite, p["answer"])
        n = len(s.tok.encode(rewrite, add_special_tokens=False)) if rewrite else 0
        bad = ("ran out of room" if o["truncated"] else "no rewrite after its thinking" if not rewrite else
               "no boxed answer" if ans is None else "answer differs from the key" if not right else
               "holds a think tag" if "<think>" in rewrite or "</think>" in rewrite else
               "mentions its source" if META.search(rewrite) else
               "too short" if n < a.min_len else "too long" if n > a.max_len else
               "not much shorter than its source" if n > a.max_share * src["n_tokens"] else "")
        x = {"id": p["id"], "sample": k, "source_tokens": src["n_tokens"], "gen_tokens": o["n_tokens"],
             "prompt_tokens": len(ptoks), "rewrite_tokens": n, "answer": ans, "correct": right, "dropped": bad,
             "rewrite": rewrite}
        fh.write(json.dumps(x) + "\n")
        fh.flush()
        rows.append((x, toks))
        print(f"{p['id']:16s} source {src['n_tokens'] / 1e3:5.1f}k -> {n / 1e3:4.1f}k  (rewriter wrote "
              f"{o['n_tokens'] / 1e3:4.1f}k)  {bad or 'kept'}", flush=True)

    await asyncio.gather(*[one(*j) for j in jobs])
    fh.close()

    rows.sort(key=lambda z: z[0]["id"])
    kept = [(x, toks) for x, toks in rows if not x["dropped"]]
    held = set(random.Random(a.seed).sample([x["id"] for x, _ in kept], min(a.n_probe, len(kept) // 10)))
    train, probe = [], []
    for x, toks in kept:
        ex = {"id": x["id"], "sample": x["sample"], "prompt_ids": toks,
              "completion_ids": completion_ids(s, x["rewrite"], x["answer"])}
        if x["id"] in held:
            probe.append({**ex, "half": "A"})
        else:
            train.append(ex)
    for name, R in (("train", train), ("probe", probe)):
        with open(out / f"{name}.jsonl", "w") as f:
            for ex in R:
                f.write(json.dumps(ex) + "\n")

    drops = {}
    for x, _ in rows:
        if x["dropped"]:
            drops[x["dropped"]] = drops.get(x["dropped"], 0) + 1

    def q(v, p):
        v = sorted(v)
        return v[int(p * (len(v) - 1))] if v else None

    L = [x["rewrite_tokens"] for x, _ in kept]
    S = [x["source_tokens"] for x, _ in kept]
    C = [len(ex["prompt_ids"]) + len(ex["completion_ids"]) for ex in train]
    stats = {"screened": len(screen), "skipped": why, "rewritten": len(rows), "dropped": drops, "kept": len(kept),
             "train": len(train), "probe": len(probe), "train_tokens": sum(C),
             "rewrite_tokens": {p: q(L, f) for p, f in (("p10", .1), ("median", .5), ("p90", .9), ("max", 1))},
             "source_tokens": {p: q(S, f) for p, f in (("p10", .1), ("median", .5), ("p90", .9), ("max", 1))},
             "rewriter_generated": sum(x["gen_tokens"] for x, _ in rows),
             "args": vars(a), "template": COMPRESS_TMPL}
    json.dump(stats, open(RUNS / f"{a.out}_data.json", "w"), indent=1)
    print(f"== rewritten {len(rows)}, kept {len(kept)} ({len(kept) / max(1, len(rows)):.0%}); dropped: {drops}", flush=True)
    if kept:
        print(f"== kept rewrites: median {q(L, .5)} tokens (p10 {q(L, .1)}, p90 {q(L, .9)}, longest {q(L, 1)}); their "
              f"sources: median {q(S, .5)}, so the median target is {q(L, .5) / q(S, .5):.0%} of its source", flush=True)
        print(f"== train {len(train)} examples, {sum(C) / 1e6:.2f}M tokens per epoch; probe {len(probe)} held-out problems",
              flush=True)
    if len(train) < a.min_examples:
        sys.exit(f"only {len(train)} training examples (need {a.min_examples}): stopping the chain here")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="data/aime_pool.jsonl")
    ap.add_argument("--screen", default="runs/screen_aime_q35.jsonl")
    ap.add_argument("--out", default="short", help="folder under runs/ (and runs/{out}_data.json)")
    ap.add_argument("--key", default="short_v1", help="cache tag of the rewrite call; change it with the template")
    ap.add_argument("--max_source", type=int, default=48000, help="longest source sample, in tokens")
    ap.add_argument("--max_new", type=int, default=16000, help="most tokens the rewriter may generate")
    ap.add_argument("--min_len", type=int, default=150)
    ap.add_argument("--max_len", type=int, default=12000)
    ap.add_argument("--max_share", type=float, default=0.6, help="rewrite length as a share of its source, at most")
    ap.add_argument("--n_probe", type=int, default=16, help="kept problems held out of training as probes")
    ap.add_argument("--min_examples", type=int, default=500)
    ap.add_argument("--max_missing", type=int, default=5, help="sources allowed to be missing from the cache")
    ap.add_argument("--limit", type=int, default=0, help="only the first N screened problems (test)")
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    asyncio.run(main(ap.parse_args()))
