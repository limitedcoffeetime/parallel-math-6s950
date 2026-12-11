"""Port check: does our own vLLM server reproduce Tinker's Qwen3.5-9B samples, and how fast is it?

Samples fresh answers (key_extra forces new samples instead of cache hits) for a spread of the 93 problems
and compares accuracy, length and truncation with the Tinker 64k baseline on the same problems.
Writes runs/vllm_check_{label}.json with the comparison and the measured throughput.

Usage (inside a Slurm job with a vLLM server up):
  PM_BACKEND=vllm python -m pm.vllm_check --n_problems 12 --n 8 --label h100
"""

import argparse
import asyncio
import json
import random
import time

from pm.baseline import user_msg
from pm.common import CTX, RUNS, Sampler, grade, load_bench, split_thinking

MODEL = "Qwen/Qwen3.5-9B"
BENCHES = ["hmmt_nov_2025", "aime_2026", "hmmt_feb_2026"]


def tinker_ref():
    ref = {}
    for b in BENCHES:
        for l in open(RUNS / f"baseline_q35_{b}.jsonl"):
            x = json.loads(l)
            ss = x["samples"]
            ref[x["id"]] = {"acc": sum(s["correct"] for s in ss) / len(ss),
                            "tok": sum(s["n_tokens"] for s in ss) / len(ss),
                            "trunc": sum(s["truncated"] for s in ss) / len(ss), "n": len(ss)}
    return ref


async def main(a):
    ref = tinker_ref()
    rows = {r["id"]: r for b in BENCHES for r in load_bench(b)}
    # spread over difficulty: sort by Tinker accuracy, take evenly spaced problems
    ids = sorted(ref, key=lambda i: (ref[i]["acc"], i))
    step = len(ids) / a.n_problems
    pick = [ids[int(k * step + step / 2)] for k in range(a.n_problems)]
    s = Sampler(MODEL, tag=f"vllm_check_{a.label}", max_concurrency=a.n_problems)
    max_tokens = CTX[MODEL] - 1268
    t0 = time.time()

    async def one(pid):
        outs = await s.chat(user_msg(rows[pid]["problem"]), n=a.n, max_tokens=max_tokens, key_extra=f"vllm_check_{a.label}")
        g = []
        for o in outs:
            _, final = split_thinking(o["text"])
            g.append(grade(final or o["text"], rows[pid]["answer"])[1])
        r = {"id": pid, "acc": sum(g) / len(g), "tok": sum(o["n_tokens"] for o in outs) / len(outs),
             "trunc": sum(o["truncated"] for o in outs) / len(outs), "sampled": sum(o["n_tokens"] for o in outs),
             "prompt": outs[0]["prompt_tokens"], "tinker": ref[pid]}
        print(f"{pid:22s} vllm acc={r['acc']:.2f} tok={r['tok']:6.0f} | tinker acc={ref[pid]['acc']:.2f} "
              f"tok={ref[pid]['tok']:6.0f}  t={time.time()-t0:5.0f}s", flush=True)
        return r

    res = await asyncio.gather(*[one(p) for p in pick])
    wall = time.time() - t0
    sampled = sum(r["sampled"] for r in res)
    summ = {
        "label": a.label, "n_problems": len(res), "n_per_problem": a.n, "wall_s": wall, "sampled_tokens": sampled,
        "tok_per_s": sampled / wall,
        "vllm": {k: sum(r[k] for r in res) / len(res) for k in ("acc", "tok", "trunc")},
        "tinker_same_problems": {k: sum(r["tinker"][k] for r in res) / len(res) for k in ("acc", "tok", "trunc")},
        "problems": res,
    }
    print(json.dumps({k: v for k, v in summ.items() if k != "problems"}, indent=1), flush=True)
    json.dump(summ, open(RUNS / f"vllm_check_{a.label}.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_problems", type=int, default=12)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--label", default="h100")
    asyncio.run(main(ap.parse_args()))
