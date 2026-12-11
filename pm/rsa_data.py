"""Generate RSA distillation data on Polaris training problems.

Per problem:
  round 0: 8 independent thinking-mode samples (same prompt as the eval baseline)
  round 1: 8 aggregations, each reading a random 4 of the round-0 write-ups (same AGG prompt as pm.methods)
Full texts are stored so we can build two matched student training sets:
  RFT control:  problem -> correct round-0 sample
  RSA distill:  problem -> correct round-1 aggregator output (re-prompted with the problem only)

Problems: Polaris-53K with difficulty 1/8..4/8 (pass rate of Polaris's reference model), exact-text
deduplicated against every eval benchmark.

Usage: uv run python -m pm.rsa_data --n_problems 100 --name rsa_pilot
"""

import argparse
import asyncio
import glob
import hashlib
import json
import random

import pandas as pd

from pm.common import BOX_INSTR, DATA, RUNS, Sampler, grade, split_thinking
from pm.methods import AGG_TMPL, writeup

N0, K = 8, 4
MAXTOK = 31500


def eval_texts():
    s = set()
    for f in glob.glob(str(DATA / "*.json")):
        try:
            for r in json.load(open(f)):
                s.add(" ".join(str(r["problem"]).split())[:200])
        except Exception:
            pass
    return s


def pick(n, seed=0, skip=0, diffs=("1/8", "2/8", "3/8", "4/8")):
    df = pd.read_parquet(DATA / "threadweaver/polaris-data-53K.parquet")
    df = df[df.difficulty.isin(list(diffs))]
    ev = eval_texts()
    rows = []
    for _, r in df.iterrows():
        q = r["prompt"][0]["content"]
        if " ".join(q.split())[:200] in ev:
            continue
        rows.append({"id": f"polaris/{r['extra_info']['index']}", "problem": q,
                     "answer": str(r["reward_model"]["ground_truth"]), "difficulty": r["difficulty"]})
    random.Random(seed).shuffle(rows)
    return rows[skip: skip + n]


async def one(s, r, round1=True):
    msgs = [{"role": "user", "content": r["problem"].strip() + "\n\n" + BOX_INSTR}]
    r0 = await s.chat(msgs, n=N0, max_tokens=MAXTOK)
    samples = []
    for o in r0:
        _, final = split_thinking(o["text"])
        a, ok = grade(final or o["text"], r["answer"])
        samples.append({"text": o["text"], "final": final[-3000:], "answer": a, "correct": ok,
                        "n_tokens": o["n_tokens"], "truncated": o["truncated"]})
    rng = random.Random(int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16))
    subsets = [rng.sample(range(N0), K) for _ in range(N0)]

    async def agg(sub):
        content = AGG_TMPL.format(k=K, problem=r["problem"].strip(),
                                  cands="\n".join(writeup(samples[j], q + 1) for q, j in enumerate(sub)))
        o = (await s.chat([{"role": "user", "content": content}], n=1, max_tokens=MAXTOK - 6000, key_extra="rsa1"))[0]
        _, final = split_thinking(o["text"])
        a, ok = grade(final or o["text"], r["answer"])
        return {"subset": sub, "text": o["text"], "answer": a, "correct": ok, "n_tokens": o["n_tokens"],
                "prompt_tokens": o["prompt_tokens"], "truncated": o["truncated"]}

    aggs = await asyncio.gather(*[agg(sub) for sub in subsets]) if round1 else []
    return {**r, "round0": samples, "round1": aggs}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_problems", type=int, default=100)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--name", default="rsa_pilot")
    ap.add_argument("--diffs", default="1/8,2/8,3/8,4/8")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_round1", action="store_true")
    ap.add_argument("--exclude", default="", help="jsonl files whose problem ids to skip")
    a = ap.parse_args()
    s = Sampler("Qwen/Qwen3-8B", tag=a.name, max_concurrency=96)
    excl = {json.loads(l)["id"] for f in a.exclude.split(",") if f for l in open(f)}
    rows = [r for r in pick(a.n_problems + len(excl), seed=a.seed, skip=a.skip, diffs=a.diffs.split(",")) if r["id"] not in excl][: a.n_problems]
    out_f = RUNS / f"{a.name}.jsonl"
    done = set()
    if out_f.exists():
        done = {json.loads(l)["id"] for l in open(out_f)}
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} problems, {len(todo)} to do", flush=True)
    lock = asyncio.Lock()
    stats = {"n": 0, "r0": 0, "r1": 0}

    async def run(r):
        x = await one(s, r, round1=not a.no_round1)
        async with lock:
            with open(out_f, "a") as f:
                f.write(json.dumps(x) + "\n")
            stats["n"] += 1
            stats["r0"] += sum(y["correct"] for y in x["round0"]) / N0
            stats["r1"] += sum(y["correct"] for y in x["round1"]) / N0 if x["round1"] else 0
            n = stats["n"]
            print(f"[{n}/{len(todo)}] {x['id']} r0={sum(y['correct'] for y in x['round0'])}/8 "
                  f"r1={sum(y['correct'] for y in x['round1'])}/8 | mean r0={stats['r0']/n:.3f} r1={stats['r1']/n:.3f} "
                  f"usd={s.ledger.total():.2f}", flush=True)

    await asyncio.gather(*[run(r) for r in todo])


if __name__ == "__main__":
    asyncio.run(main())
