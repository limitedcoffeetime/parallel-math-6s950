"""Team / parallel inference methods, all on top of Qwen3-8B (thinking mode) via Tinker.

Every method reports, per problem and per independent run:
  answer, correct, gen_tokens (all sampled tokens across every call — the compute cost),
  prefill_tokens, latency_tokens (critical path: tokens on the longest sequential chain).

Solver stages reuse the cached independent baseline samples (pm.baseline), split into
disjoint groups, so a method's extra cost is only what it adds on top of those samples,
and the comparison with majority vote over the same samples is exact.

Methods
  agg      K independent solvers -> one aggregator reads their write-ups and re-solves.
  rsa      Recursive self-aggregation (population N, subsets of K, T rounds, then majority).
  debate   N agents; round 2 each re-solves after reading the others' round-1 write-ups; majority.
  plan     Planner proposes M distinct approaches -> one worker per approach -> aggregator.
  pr1      Parallel-R1 format, prompt-only: main stream forks into 2 independent <Path>s at each
           <Parallel>, then writes a <Summary> over them (their inference engine, v3 loop).

Usage: uv run python -m pm.methods agg --k 4 --benches aime_2026,...
"""

import argparse
import asyncio
import hashlib
import json
import random
import re
from collections import Counter

from pm.common import BOX_INSTR, CTX as CTXS, FTAG, RUNS, Sampler, grade, load_bench, split_thinking

CTX = 32768  # set from --model in main()
SAFETY = 300


def load_baseline(bench, tag=""):
    return {json.loads(l)["id"]: json.loads(l) for l in open(RUNS / f"baseline_{tag}{bench}.jsonl")}


def writeup(sample, i):
    f = sample["final"].strip()
    if not f:
        f = "(This solver ran out of space before writing a final solution.)"
    return f"--- Solution {i} ---\n{f}\n"


AGG_TMPL = """Here is a math problem, followed by {k} candidate solutions written independently by other solvers. Some or all of the candidates may be wrong, and they may disagree with each other.

Problem:
{problem}

{cands}
Examine the candidates critically: identify where they disagree, check their key steps, and find any errors. Then work out the correct answer yourself, using whatever is right in the candidates (it is possible that none of them is correct). """ + BOX_INSTR.replace("{", "{{").replace("}", "}}")

DEBATE_TMPL = """Problem:
{problem}

Earlier, you wrote this solution:
{own}
Other agents independently wrote these solutions:
{cands}
Using the other agents' reasoning as additional information, re-examine the problem carefully. Check where the solutions disagree and which steps are wrong, then give your updated answer. """ + BOX_INSTR.replace("{", "{{").replace("}", "}}")

PLAN_TMPL = """Problem:
{problem}

Do NOT solve this problem. Instead, propose {m} substantially different strategies a strong competitor could use to solve it (for example: different decompositions, invariants, coordinate choices, counting methods, algebraic vs. geometric vs. computational routes). For each strategy write 2-3 sentences describing the plan, without carrying it out and without stating any answer.

Format exactly:
Strategy 1: ...
Strategy 2: ...
(and so on up to Strategy {m})"""

WORKER_TMPL = """{problem}

Solve this problem using the following strategy:
{strategy}

Follow the strategy if it works. If it turns out to be unworkable, say so briefly and solve the problem by another route. """ + BOX_INSTR.replace("{", "{{").replace("}", "}}")

PR1_TMPL = """Solve the following problem step by step.
During the reasoning process, whenever you encounter a step that may benefit from multiple perspectives or independent reasoning, insert a parallel block at that point.

Within each parallel block:
Begin the block with <Parallel>.
Include at least two distinct and independent reasoning paths.
Each path must be enclosed within <Path> and </Path> tags.
Do not include any ordering information or cross-references between paths, as they are generated simultaneously and independently.
Close the block with </Parallel>.
Immediately after each </Parallel>, write a concise summary of insights or conclusions drawn from all paths, enclosed in <Summary> and </Summary> tags.

Repeat this process adaptively as needed throughout the reasoning.
Do not explicitly mention that you are triggering parallel thinking—just insert the parallel block naturally within the reasoning chain.

Put your final answer within \\boxed{{}}.

Problem: {problem}"""


def majority(answers_ok):
    """answers_ok: list of (answer, correct). Majority over non-None answers; ties broken by first seen."""
    vals = [(a, ok) for a, ok in answers_ok if a is not None]
    if not vals:
        return None, False
    c = Counter(a for a, _ in vals)
    top = max(c.values())
    for a, ok in vals:
        if c[a] == top:
            return a, ok
    return None, False


class Runner:
    def __init__(self, model="Qwen/Qwen3-8B", tag="methods"):
        self.s = Sampler(model, tag=tag, max_concurrency=48)
        self.nothink = Sampler(model, tag=tag, max_concurrency=48,
                               renderer_name="qwen3_disable_thinking" if model == "Qwen/Qwen3-8B" else "qwen3_5_disable_thinking")

    async def solve(self, content, n=1, key=""):
        """Thinking-mode call. Returns list of dicts with answer/correct filled later."""
        toks = self.s.prompt_tokens([{"role": "user", "content": content}])
        mt = CTX - len(toks) - SAFETY
        outs = await self.s.sample_tokens(toks, n, mt, key_extra=key)
        res = []
        for o in outs:
            text = self.s.strip_text(o["text"])
            _, final = split_thinking(text)
            res.append({"text": text, "final": final[-3000:], "n_tokens": o["n_tokens"], "prefill": len(toks)})
        return res

    # ---------------- methods ----------------
    async def agg(self, r, base, k, run):
        idx = list(range(run * k, run * k + k))
        cands = [base["samples"][i] for i in idx]
        content = AGG_TMPL.format(k=k, problem=r["problem"].strip(), cands="\n".join(writeup(c, j + 1) for j, c in enumerate(cands)))
        o = (await self.solve(content))[0]
        ans, ok = grade(o["final"] or o["text"], r["answer"])
        solver_tok = sum(c["n_tokens"] for c in cands)
        return {"answer": ans, "correct": ok, "gen_tokens": solver_tok + o["n_tokens"], "prefill_tokens": o["prefill"],
                "latency_tokens": max(c["n_tokens"] for c in cands) + o["n_tokens"],
                "solver_majority_correct": majority([(c["answer"], c["correct"]) for c in cands])[1],
                "solver_any_correct": any(c["correct"] for c in cands), "agg_tokens": o["n_tokens"]}

    async def rsa(self, r, base, n, k, t, run):
        rng = random.Random(int(hashlib.sha256(f"{r['id']}|{run}|{n}|{k}".encode()).hexdigest()[:8], 16))
        pop = [dict(base["samples"][i]) for i in range(run * n, run * n + n)]
        gen = sum(c["n_tokens"] for c in pop)
        lat = max(c["n_tokens"] for c in pop)
        prefill = 0
        steps = [{"step": 0, "pop_acc": sum(c["correct"] for c in pop) / n,
                  "maj_correct": majority([(c["answer"], c["correct"]) for c in pop])[1], "gen_tokens": gen, "latency_tokens": lat}]
        for step in range(t):
            subsets = [rng.sample(range(n), k) for _ in range(n)]
            jobs = []
            for si, sub in enumerate(subsets):
                content = AGG_TMPL.format(k=k, problem=r["problem"].strip(),
                                          cands="\n".join(writeup(pop[j], q + 1) for q, j in enumerate(sub)))
                jobs.append(self.solve(content, key=f"rsa{step}"))
            outs = [x[0] for x in await asyncio.gather(*jobs)]
            newpop = []
            for o in outs:
                ans, ok = grade(o["final"] or o["text"], r["answer"])
                newpop.append({"final": o["final"], "answer": ans, "correct": ok, "n_tokens": o["n_tokens"]})
                gen += o["n_tokens"]
                prefill += o["prefill"]
            lat += max(o["n_tokens"] for o in outs)
            pop = newpop
            steps.append({"step": step + 1, "pop_acc": sum(c["correct"] for c in pop) / n,
                          "maj_correct": majority([(c["answer"], c["correct"]) for c in pop])[1],
                          "gen_tokens": gen, "latency_tokens": lat})
        ans, ok = majority([(c["answer"], c["correct"]) for c in pop])
        return {"answer": ans, "correct": ok, "gen_tokens": gen, "prefill_tokens": prefill, "latency_tokens": lat,
                "final_pop_acc": sum(c["correct"] for c in pop) / n, "steps": steps}

    async def debate(self, r, base, n, run):
        agents = [base["samples"][i] for i in range(run * n, run * n + n)]
        jobs = []
        for i, a in enumerate(agents):
            others = [x for j, x in enumerate(agents) if j != i]
            content = DEBATE_TMPL.format(problem=r["problem"].strip(), own=writeup(a, "(yours)"),
                                         cands="\n".join(writeup(x, q + 1) for q, x in enumerate(others)))
            jobs.append(self.solve(content, key="debate"))
        outs = [x[0] for x in await asyncio.gather(*jobs)]
        graded = [grade(o["final"] or o["text"], r["answer"]) for o in outs]
        ans, ok = majority(graded)
        return {"answer": ans, "correct": ok,
                "gen_tokens": sum(a["n_tokens"] for a in agents) + sum(o["n_tokens"] for o in outs),
                "prefill_tokens": sum(o["prefill"] for o in outs),
                "latency_tokens": max(a["n_tokens"] for a in agents) + max(o["n_tokens"] for o in outs),
                "round2_acc": sum(g[1] for g in graded) / n}

    async def plan(self, r, base, m, run):
        toks = self.nothink.prompt_tokens([{"role": "user", "content": PLAN_TMPL.format(problem=r["problem"].strip(), m=m)}])
        p = (await self.nothink.sample_tokens(toks, 1, 1500, key_extra=f"plan{run}"))[0]
        ptext = self.nothink.strip_text(p["text"])
        strategies = re.findall(r"Strategy\s*\d+\s*:\s*(.+?)(?=\n\s*\**Strategy\s*\d+|\Z)", ptext, re.S)
        strategies = [s.strip() for s in strategies if s.strip()][:m]
        while len(strategies) < m:
            strategies.append("Use whatever method you think is best.")
        workers = await asyncio.gather(*[self.solve(WORKER_TMPL.format(problem=r["problem"].strip(), strategy=s), key=f"w{run}") for s in strategies])
        workers = [w[0] for w in workers]
        wg = []
        for w in workers:
            a, ok = grade(w["final"] or w["text"], r["answer"])
            wg.append({"final": w["final"], "answer": a, "correct": ok, "n_tokens": w["n_tokens"]})
        content = AGG_TMPL.format(k=m, problem=r["problem"].strip(), cands="\n".join(writeup(c, j + 1) for j, c in enumerate(wg)))
        o = (await self.solve(content, key=f"pj{run}"))[0]
        ans, ok = grade(o["final"] or o["text"], r["answer"])
        return {"answer": ans, "correct": ok,
                "gen_tokens": p["n_tokens"] + sum(w["n_tokens"] for w in wg) + o["n_tokens"],
                "prefill_tokens": len(toks) + sum(w["prefill"] for w in workers) + o["prefill"],
                "latency_tokens": p["n_tokens"] + max(w["n_tokens"] for w in wg) + o["n_tokens"],
                "worker_acc": sum(w["correct"] for w in wg) / m,
                "worker_majority_correct": majority([(w["answer"], w["correct"]) for w in wg])[1],
                "strategies": strategies}

    async def pr1(self, r, run, think=True, num_paths=2, max_blocks=4, path_cap=8192, sum_cap=1024):
        """Parallel-R1 v3 inference loop, prompt-only, on Qwen3-8B."""
        sm = self.s if think else self.nothink
        toks = sm.prompt_tokens([{"role": "user", "content": PR1_TMPL.format(problem=r["problem"].strip())}])
        tok = sm.tok
        text = ""
        gen = lat = 0
        prefill = 0
        blocks = 0
        end = "<|im_end|>"
        key = f"pr1-{run}-{think}"

        def ctx():
            return toks + tok.encode(text, add_special_tokens=False)

        while True:
            c = ctx()
            room = CTX - len(c) - SAFETY
            if room < 200:
                break
            stop = [end] if blocks >= max_blocks else ["<Parallel>", end]
            o = (await sm.sample_tokens(c, 1, room, key_extra=key, stop=stop))[0]
            gen += o["n_tokens"]
            lat += o["n_tokens"]
            prefill += len(c)
            seg = o["text"]
            text += seg
            if not seg.rstrip().endswith("<Parallel>") or blocks >= max_blocks:
                break
            blocks += 1
            c = ctx() + tok.encode("\n<Path>", add_special_tokens=False)
            room = min(path_cap, CTX - len(c) - SAFETY)
            if room < 200:
                break
            paths = await sm.sample_tokens(c, num_paths, room, key_extra=key + f"p{blocks}", stop=["</Path>", end])
            gen += sum(p["n_tokens"] for p in paths)
            lat += max(p["n_tokens"] for p in paths)
            prefill += len(c) * num_paths
            body = "".join("\n<Path>" + p["text"].replace("</Path>", "").replace(end, "") + "</Path>" for p in paths)
            text += body + "\n</Parallel>\n<Summary>"
            c = ctx()
            room = min(sum_cap, CTX - len(c) - SAFETY)
            if room < 100:
                break
            sm_ = (await sm.sample_tokens(c, 1, room, key_extra=key + f"s{blocks}", stop=["</Summary>", end]))[0]
            gen += sm_["n_tokens"]
            lat += sm_["n_tokens"]
            prefill += len(c)
            text += sm_["text"].replace("</Summary>", "") + "</Summary>\n"
        text = text.replace(end, "")
        _, final = split_thinking(text)
        ans, ok = grade(final or text, r["answer"])
        return {"answer": ans, "correct": ok, "gen_tokens": gen, "prefill_tokens": prefill, "latency_tokens": lat,
                "blocks": blocks, "has_think_close": "</think>" in text, "text_tail": text[-1500:]}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method")
    ap.add_argument("--benches", default="aime_2026,hmmt_feb_2026,hmmt_nov_2025")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--t", type=int, default=1)
    ap.add_argument("--runs", type=int, default=0, help="0 = as many disjoint runs as the 16 baseline samples allow")
    ap.add_argument("--nothink", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--ctx", type=int, default=0, help="override the model's context (e.g. 32768 for the Qwen3.5 32k ablation)")
    ap.add_argument("--tag", default=None, help="override the file prefix (e.g. q35c32_)")
    ap.add_argument("--base_tag", default=None, help="read round-0 samples from baseline_{base_tag}* instead of baseline_{tag}*")
    a = ap.parse_args()
    global CTX
    CTX = a.ctx or CTXS[a.model]
    tag = FTAG[a.model] if a.tag is None else a.tag
    R = Runner(a.model, tag=f"{tag}methods" if tag else "methods")
    for b in a.benches.split(","):
        rows = load_bench(b)
        if a.limit:
            rows = rows[: a.limit]
        base = load_baseline(b, tag if a.base_tag is None else a.base_tag) if a.method != "pr1" else {}
        if a.method == "agg":
            name, runs, fn = f"agg_k{a.k}", a.runs or 16 // a.k, lambda r, i: R.agg(r, base[r["id"]], a.k, i)
        elif a.method == "rsa":
            name, runs, fn = f"rsa_n{a.n}_k{a.k}_t{a.t}", a.runs or 16 // a.n, lambda r, i: R.rsa(r, base[r["id"]], a.n, a.k, a.t, i)
        elif a.method == "debate":
            name, runs, fn = f"debate_n{a.n}", a.runs or 16 // a.n, lambda r, i: R.debate(r, base[r["id"]], a.n, i)
        elif a.method == "plan":
            name, runs, fn = f"plan_m{a.k}", a.runs or 4, lambda r, i: R.plan(r, None, a.k, i)
        elif a.method == "pr1":
            name, runs, fn = f"pr1_{'nothink' if a.nothink else 'think'}", a.runs or 4, lambda r, i: R.pr1(r, i, think=not a.nothink)
        else:
            raise SystemExit("unknown method")

        async def one(r):
            res = await asyncio.gather(*[fn(r, i) for i in range(runs)])
            acc = sum(x["correct"] for x in res) / runs
            print(f"{name} {r['id']:22s} acc={acc:.2f} gen={sum(x['gen_tokens'] for x in res)/runs:8.0f} "
                  f"usd={R.s.ledger.total() + R.nothink.ledger.total():.2f}", flush=True)
            return {"id": r["id"], "gt": r["answer"], "runs": res}

        out = await asyncio.gather(*[one(r) for r in rows])
        suffix = f"_limit{a.limit}" if a.limit else ""
        with open(RUNS / f"method_{tag}{name}_{b}{suffix}.jsonl", "w") as f:
            for x in out:
                f.write(json.dumps(x) + "\n")
        acc = sum(sum(y["correct"] for y in x["runs"]) / len(x["runs"]) for x in out) / len(out)
        print(f"== {name} {b}: acc={acc:.3f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
