"""Thinking-budget distillation, step 3: accuracy at small token budgets (GPU job; the job's vLLM server serves the
base model or the student under the name given as --label, see slurm/pm_job.sh PM_SERVED / PM_ADAPTER).

Each problem gets one ordinary run (pm.baseline's exact call: --n samples, sampled with the full 64k limit). The same
samples are then scored at every cap, two ways:
  plain    a sample counts at cap C only if it finished within C tokens and is correct; one still running at C is wrong;
  forced   s1's rule (arXiv 2501.19393, section 3.1): a sample still running at C has its thinking cut so that
           everything fits in C tokens, then "</think>" and "Final Answer: $\\boxed{" are appended and the model writes
           its answer. Samples that finished within C keep their own answer. This is the base model's cheapest way to
           meet a budget, so the student has to beat it.
--brief adds a second arm on the same server: the same problems with an instruction to think briefly (BRIEF_INSTR) in
place of the usual "reason step by step". If that alone matches the student, fine-tuning added nothing.

Writes runs/budget_{label}_{bench}.jsonl (and runs/budget_{label}_brief_{bench}.jsonl); pm.budget_report compares them.
Usage (GPU jobs): PM_SERVED=base_vllm sbatch ... slurm/pm_job.sh pm.budget_eval --label base_vllm --brief
                  PM_ADAPTER=short    sbatch ... slurm/pm_job.sh pm.budget_eval --label short
"""

import argparse
import asyncio
import json
import os

from pm.baseline import user_msg
from pm.common import CTX, RUNS, Sampler, grade, load_bench, split_thinking
from pm.short_data import ANSWER_PREFIX, MODEL

BENCHES = ["aime_2026", "hmmt_feb_2026", "hmmt_nov_2025"]
# pm.baseline's limit: the full budget. PM_MAXTOK fixes it when the context is made larger only to fit a long prompt
# (pm.ladder_prompt): PM_CTX=90112 PM_MAXTOK=80652 thinks exactly as long as an 81,920-context run.
MAXTOK = int(os.environ.get("PM_MAXTOK", CTX[MODEL] - 1268))
CAPS = [8192, 16384, 32768]
ANSWER_MAX = 128  # tokens a forced answer may take
BRIEF_INSTR = ("Think as briefly as you can: take the most direct approach that works, carry out only the calculations "
               "the answer depends on, and do not explore alternatives or re-check steps you have finished. "
               "Put your final answer within \\boxed{}.")


def brief_msg(problem):
    return [{"role": "user", "content": problem.strip() + "\n\n" + BRIEF_INSTR}]


def cap_name(c):
    return "full" if c == MAXTOK else f"{round(c / 1024)}k"


async def main(a):
    s = Sampler(MODEL, tag=f"budget_{a.label}", max_concurrency=a.concurrency, model_path=a.label)
    end_think = s.tok.convert_tokens_to_ids("</think>")
    # the same closing the student was trained to write after its thinking (pm.short_data.completion_ids)
    forced = s.tok.encode("\n</think>" + ANSWER_PREFIX, add_special_tokens=False)
    assert forced.count(end_think) == 1
    room = len(forced) + ANSWER_MAX
    caps = sorted({int(c) for c in a.caps.split(",")} | {MAXTOK})
    assert caps[0] > 4 * room and caps[-1] == MAXTOK
    arms = [(a.label, user_msg)] + ([(f"{a.label}_brief", brief_msg)] if a.brief else [])

    async def one_sample(prompt, o, gt, i):
        gen = o["tokens"]
        _, final = split_thinking(o["text"])
        ans, ok = grade(final or o["text"], gt)
        p = gen.index(end_think) if end_think in gen else None
        rec = {"answer": ans, "correct": ok, "n_tokens": len(gen), "truncated": o["truncated"], "think_tokens": p,
               "final": final[-600:], "caps": {}}
        # caps in rising order, one after the other: each forced prompt extends the one before it, so the server
        # can reuse what it already read
        for c in caps:
            done = not o["truncated"] and len(gen) <= c
            x = {"done": done, "plain": done and ok, "tokens": min(len(gen), c)}
            if done:
                x.update(forced=ok, forced_tokens=len(gen))
            else:
                cut = min(len(gen) if p is None else p, c - room)
                seg = (await s.sample_tokens(prompt + gen[:cut] + forced, 1, ANSWER_MAX, key_extra=f"force_{c}_{i}"))[0]
                text = ANSWER_PREFIX + s.strip_text(seg["text"])
                fa, fok = grade(text, gt)
                x.update(forced=fok, forced_tokens=cut + len(forced) + seg["n_tokens"], forced_answer=fa,
                         forced_text=text[:200])
            rec["caps"][str(c)] = x
        return rec

    async def one_problem(name, msg, r):
        prompt = s.prompt_tokens(msg(r["problem"]))
        assert len(prompt) + MAXTOK <= CTX[MODEL], f"{r['id']}: prompt of {len(prompt)} tokens leaves no room"
        outs = await s.chat(msg(r["problem"]), n=a.n, max_tokens=MAXTOK)
        S = await asyncio.gather(*[one_sample(prompt, o, r["answer"], i) for i, o in enumerate(outs)])
        print(f"{name:20s} {r['id']:22s} tokens {sum(x['n_tokens'] for x in S) / len(S) / 1e3:5.1f}k  right (plain/forced) " +
              "  ".join(f"{cap_name(c)} {sum(x['caps'][str(c)]['plain'] for x in S)}/{sum(x['caps'][str(c)]['forced'] for x in S)}"
                        for c in caps) + f"  of {len(S)}", flush=True)
        return {"id": r["id"], "gt": r["answer"], "samples": S}

    async def one_group(name, msg, b):
        rows = load_bench(b)
        if a.ids:
            rows = [r for r in rows if r["id"] in a.ids.split(",")]
        res = await asyncio.gather(*[one_problem(name, msg, r) for r in (rows[: a.limit] if a.limit else rows)])
        with open(RUNS / f"budget_{name}_{'ids_' if a.ids else ''}{b}.jsonl", "w") as f:
            for x in res:
                f.write(json.dumps(x) + "\n")
        print(f"== wrote runs/budget_{name}_{'ids_' if a.ids else ''}{b}.jsonl ({len(res)} problems)", flush=True)
        return name, res

    out = await asyncio.gather(*[one_group(name, msg, b) for name, msg in arms for b in a.benches.split(",")])
    for name, _ in arms:
        P = [x["samples"] for n, res in out if n == name for x in res]
        S = [z for p in P for z in p]

        def m(c, k):  # mean over problems of the per-problem mean, as in pm.baseline
            return sum(sum(z["caps"][str(c)][k] for z in p) / len(p) for p in P) / len(P)

        print(f"\n== {name}: {len(P)} problems x {a.n} samples; mean {sum(z['n_tokens'] for z in S) / len(S) / 1e3:.1f}k tokens, "
              f"median {sorted(z['n_tokens'] for z in S)[len(S) // 2] / 1e3:.1f}k", flush=True)
        print(f"   {'cap':>5s} {'finished':>9s} {'plain':>7s} {'forced':>7s} {'tokens: plain':>14s} {'forced':>7s}")
        for c in caps:
            print(f"   {cap_name(c):>5s} {m(c, 'done'):9.1%} {m(c, 'plain'):7.3f} {m(c, 'forced'):7.3f} "
                  f"{m(c, 'tokens') / 1e3:13.1f}k {m(c, 'forced_tokens') / 1e3:6.1f}k", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="name the model is served under; also names the cache and the output")
    ap.add_argument("--brief", action="store_true", help="also run the 'think briefly' prompt as {label}_brief")
    ap.add_argument("--benches", default=",".join(BENCHES))
    ap.add_argument("--n", type=int, default=8, help="samples per problem")
    ap.add_argument("--caps", default=",".join(map(str, CAPS)), help="token caps; the full budget is always added")
    ap.add_argument("--limit", type=int, default=0, help="only the first N problems of each benchmark (test)")
    ap.add_argument("--ids", default="", help="only these problem ids (comma-separated); output is budget_{label}_ids_{bench}.jsonl")
    ap.add_argument("--concurrency", type=int, default=512)
    asyncio.run(main(ap.parse_args()))
