"""Contamination probes (after Wu et al. 2025, 'Reasoning or Memorization').

1. Partial-prompt completion: feed the first 60% of a problem as raw text (no chat template),
   greedy-decode, and measure how much of the true remainder the model reproduces
   (ROUGE-L F1 over words, and exact match).
2. Direct answer: ask for only the final answer with thinking disabled. Memorized problems are
   answered far above what no-reasoning accuracy should allow on hard contest problems.

Usage: uv run python -m pm.contamination Qwen/Qwen3-8B
"""

import asyncio
import json
import random
import re
import sys

from pm.common import RUNS, Sampler, grade, load_bench

SETS = [
    ("math500", "2021 (known-contaminated control)"),
    ("aime_2024_I", "Feb 2024"),
    ("aime_2024_II", "Feb 2024"),
    ("aime_2025", "Feb 2025"),
    ("hmmt_feb_2025", "Feb 2025"),
    ("brumo_2025", "Apr 2025"),
    ("smt_2025", "Apr 2025"),
    ("cmimc_2025", "Apr 2025"),
    ("hmmt_nov_2025", "Nov 2025"),
    ("aime_2026", "Feb 2026"),
    ("hmmt_feb_2026", "Feb 2026"),
]


def words(s):
    return re.findall(r"\S+", s)


def rouge_l(a, b):
    a, b = words(a), words(b)
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    l = prev[-1]
    p, r = l / len(a), l / len(b)
    return 0 if l == 0 else 2 * p * r / (p + r)


async def probe(model):
    s = Sampler(model, tag="contamination")
    direct = Sampler(
        model,
        tag="contamination",
        renderer_name={"Qwen/Qwen3-8B": "qwen3_disable_thinking"}.get(model, "qwen3_5_disable_thinking"),
    )
    out = {}
    rng = random.Random(0)
    for name, date in SETS:
        rows = load_bench(name)
        if name == "math500":
            rows = rng.sample(rows, 100)

        async def one(r):
            text = r["problem"].strip()
            w = text.split(" ")
            cut = int(len(w) * 0.6)
            prefix, rest = " ".join(w[:cut]), " " + " ".join(w[cut:])
            n_rest = len(s.tok.encode(rest, add_special_tokens=False))
            toks = s.tok.encode(prefix, add_special_tokens=False)
            comp = (await s.sample_tokens(toks, 1, n_rest + 8, key_extra="partial", temperature=0.0, top_p=1.0, top_k=-1))[0]
            ctext = s.tok.decode(comp["tokens"], skip_special_tokens=True)[: len(rest) + 20]
            rl = rouge_l(ctext[: len(rest)], rest)
            em = " ".join(words(ctext))[: len(" ".join(words(rest)))] == " ".join(words(rest))
            d = (
                await direct.chat(
                    [{"role": "user", "content": text + "\n\nAnswer immediately with only the final answer in \\boxed{}. Do not show any work."}],
                    n=1,
                    max_tokens=64,
                    key_extra="direct",
                    temperature=0.0,
                    top_p=1.0,
                    top_k=-1,
                )
            )[0]
            _, ok = grade(d["text"], r["answer"])
            return {"id": r["id"], "rougeL": rl, "exact": em, "direct_ok": ok, "completion": ctext, "rest": rest}

        res = await asyncio.gather(*[one(r) for r in rows])
        n = len(res)
        out[name] = {
            "date": date,
            "n": n,
            "rougeL": sum(x["rougeL"] for x in res) / n,
            "exact": sum(x["exact"] for x in res) / n,
            "frac_rougeL_gt_0.6": sum(x["rougeL"] > 0.6 for x in res) / n,
            "direct_acc": sum(x["direct_ok"] for x in res) / n,
            "items": res,
        }
        o = out[name]
        print(f"{name:15s} {date:34s} n={n:3d} rougeL={o['rougeL']:.3f} exact={o['exact']:.2f} "
              f">0.6={o['frac_rougeL_gt_0.6']:.2f} direct={o['direct_acc']:.2f}", flush=True)
    tag = model.split("/")[-1]
    json.dump(out, open(RUNS / f"contamination_{tag}.json", "w"), indent=1)
    print("usd so far", s.ledger.total())


if __name__ == "__main__":
    asyncio.run(probe(sys.argv[1]))
