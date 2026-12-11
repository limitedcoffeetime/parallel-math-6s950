"""Pilot for the distillation experiment: RSA teacher data on held-out training problems, Qwen3.5-9B at 64k.

Per Polaris problem (hardest difficulty bins, deduplicated against every eval set):
  - 16 independent samples: single-sample accuracy, and the "filter" route's yield (how many ordinary
    samples already reach the answer RSA settles on);
  - RSA n=8, k=4, t=2 on the first 8 (same prompts and budget as step 3), keeping the FULL texts of the final
    population, which are what a student would be trained on;
  - optionally (--rewrite N) a standalone rewrite of up to N correct final RSA outputs per problem, with the
    references to the other candidates removed (the "rewrite" route).
Writes runs/{name}.jsonl, one line per problem; resumable (finished problems are skipped, calls are cached).

Usage (vLLM job): python -m pm.rsa_pilot --n_problems 30 --name rsa_pilot_q35 --rewrite 2
"""

import argparse
import asyncio
import hashlib
import json
import random
from collections import Counter

import pm.methods as M
from pm.common import BOX_INSTR, RUNS, grade, split_thinking
from pm.methods import AGG_TMPL, Runner, majority, writeup
from pm.rsa_data import pick

MODEL = "Qwen/Qwen3.5-9B"
N, K, T, N_SINGLE = 8, 4, 2, 16

REWRITE_TMPL = """Below is a math problem and a worked solution that was written while comparing several candidate solutions from other solvers. Rewrite it as a self-contained solution by a single solver who never saw any other solutions: keep all of the actual mathematics, including checks and corrections, but remove every reference to candidates, other solvers, or "the solutions provided". End with the final answer in \\boxed{{}}.

Problem:
{problem}

Solution to rewrite:
{solution}"""


async def one(R, r, n_rewrite):
    msgs = [{"role": "user", "content": r["problem"].strip() + "\n\n" + BOX_INSTR}]
    outs = await R.s.chat(msgs, n=N_SINGLE, max_tokens=M.CTX - 1268)  # same call as pm.baseline
    singles = []
    for o in outs:
        _, final = split_thinking(o["text"])
        a, ok = grade(final or o["text"], r["answer"])
        singles.append({"answer": a, "correct": ok, "final": final[-3000:], "n_tokens": o["n_tokens"],
                        "truncated": o["truncated"]})
    # progress line as soon as the singles are in, so a broken stage shows up in minutes, not at the very end
    print(f"{r['id']:16s} singles: acc {sum(x['correct'] for x in singles)}/{len(singles)}  mean "
          f"{sum(x['n_tokens'] for x in singles) / len(singles) / 1e3:.1f}k tok  "
          f"no answer {sum(x['answer'] is None for x in singles)}", flush=True)
    rng = random.Random(int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16))
    pop, gen, steps = [dict(x) for x in singles[:N]], sum(x["n_tokens"] for x in singles[:N]), []
    for step in range(T):
        subs = [rng.sample(range(N), K) for _ in range(N)]
        res = await asyncio.gather(*[
            R.solve(AGG_TMPL.format(k=K, problem=r["problem"].strip(),
                                    cands="\n".join(writeup(pop[j], q + 1) for q, j in enumerate(sub))), key=f"rsa{step}")
            for sub in subs])
        newpop = []
        for o in (x[0] for x in res):
            a, ok = grade(o["final"] or o["text"], r["answer"])
            newpop.append({"answer": a, "correct": ok, "final": o["final"], "n_tokens": o["n_tokens"],
                           "text": o["text"] if step == T - 1 else None})
            gen += o["n_tokens"]
        pop = newpop
        steps.append({"step": step + 1, "pop_acc": sum(c["correct"] for c in pop) / N,
                      "maj_correct": majority([(c["answer"], c["correct"]) for c in pop])[1]})
    rsa_ans, rsa_ok = majority([(c["answer"], c["correct"]) for c in pop])
    rewrites = []
    for c in [c for c in pop if c["correct"]][:n_rewrite]:
        o = (await R.solve(REWRITE_TMPL.format(problem=r["problem"].strip(), solution=c["text"]), key="rewrite"))[0]
        a, ok = grade(o["final"] or o["text"], r["answer"])
        low = o["text"].lower()
        rewrites.append({"text": o["text"], "answer": a, "correct": ok, "n_tokens": o["n_tokens"],
                         "source_tokens": c["n_tokens"],
                         "mentions_candidates": any(w in low for w in ("candidate", "solver", "solutions provided"))})
    return {"id": r["id"], "problem": r["problem"], "gt": r["answer"], "difficulty": r["difficulty"],
            "single_acc": sum(x["correct"] for x in singles) / N_SINGLE,
            "single_maj8": majority([(x["answer"], x["correct"]) for x in singles[:N]])[1],
            "rsa_answer": rsa_ans, "rsa_correct": rsa_ok, "rsa_gen_tokens": gen, "steps": steps,
            "filter_yield": sum(x["answer"] == rsa_ans for x in singles if rsa_ans is not None),
            "singles": singles, "final_pop": pop, "rewrites": rewrites}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_problems", type=int, default=30)
    ap.add_argument("--name", default="rsa_pilot_q35")
    ap.add_argument("--diffs", default="0/8,1/8,2/8")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rewrite", type=int, default=2)
    a = ap.parse_args()
    M.CTX = 65536
    R = Runner(MODEL, tag=a.name)
    R.s.sem = asyncio.Semaphore(512)
    rows = pick(a.n_problems, seed=a.seed, diffs=a.diffs.split(","))
    out_f = RUNS / f"{a.name}.jsonl"
    done = {json.loads(l)["id"] for l in open(out_f)} if out_f.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} problems, {len(todo)} to do", flush=True)
    lock = asyncio.Lock()

    async def run(r):
        x = await one(R, r, a.rewrite)
        async with lock:
            with open(out_f, "a") as f:
                f.write(json.dumps(x) + "\n")
        print(f"{x['id']:16s} diff={x['difficulty']} single={x['single_acc']:.2f} maj8={int(x['single_maj8'])} "
              f"rsa_pop={x['steps'][-1]['pop_acc']:.2f} rsa={int(x['rsa_correct'])} yield={x['filter_yield']}/16 "
              f"rewrites_ok={sum(w['correct'] for w in x['rewrites'])}/{len(x['rewrites'])}", flush=True)

    await asyncio.gather(*[run(r) for r in todo])


if __name__ == "__main__":
    asyncio.run(main())
