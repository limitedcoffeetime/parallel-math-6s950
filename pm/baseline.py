"""Independent-sample baseline: N thinking-mode samples per problem.

From these we compute pass@1, majority@k, oracle pass@k (unbiased estimators), and the
token cost per sample — the reference curve every team/parallel method is compared against.

Usage: uv run python -m pm.baseline --benches hmmt_nov_2025,aime_2026,hmmt_feb_2026 --n 16
       uv run python -m pm.baseline --model_path tinker://... --label rft   (fine-tuned student)
"""

import argparse
import asyncio
import json

from pm.common import BOX_INSTR, CTX, FTAG, RUNS, Sampler, grade, load_bench, split_thinking

MAX_TOKENS = 31500  # Qwen3-8B on Tinker: 32K context (other models: context - 1268)


def user_msg(problem):
    return [{"role": "user", "content": problem.strip() + "\n\n" + BOX_INSTR}]


async def run(benches, n, model, model_path=None, label=None):
    s = Sampler(model, tag=f"eval_{label}" if label else f"{FTAG[model]}baseline", max_concurrency=96 if label or FTAG[model] else 48, model_path=model_path)
    for b in benches:
        rows = load_bench(b)
        out_path = RUNS / (f"student_{label}_{b}.jsonl" if label else f"baseline_{FTAG[model]}{b}.jsonl")
        max_tokens = CTX[model] - 1268

        async def one(r):
            outs = await s.chat(user_msg(r["problem"]), n=n, max_tokens=max_tokens)
            samples = []
            for o in outs:
                think, final = split_thinking(o["text"])
                ans, ok = grade(final or o["text"], r["answer"])
                samples.append(
                    {"answer": ans, "correct": ok, "n_tokens": o["n_tokens"], "truncated": o["truncated"],
                     "final": final[-3000:]}
                )
            acc = sum(x["correct"] for x in samples) / len(samples)
            print(f"{r['id']:22s} gt={r['answer'][:14]:14s} acc={acc:.2f} "
                  f"meantok={sum(x['n_tokens'] for x in samples)/len(samples):7.0f} usd={s.ledger.total():.2f}", flush=True)
            return {"id": r["id"], "gt": r["answer"], "samples": samples}

        res = await asyncio.gather(*[one(r) for r in rows])
        with open(out_path, "w") as f:
            for x in res:
                f.write(json.dumps(x) + "\n")
        print(f"== {b}: pass@1={sum(sum(s_['correct'] for s_ in x['samples'])/len(x['samples']) for x in res)/len(res):.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--benches", default="hmmt_nov_2025,aime_2026,hmmt_feb_2026")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--model_path", default=None, help="tinker:// sampler checkpoint of a fine-tuned student")
    ap.add_argument("--label", default=None, help="writes runs/student_{label}_{bench}.jsonl")
    a = ap.parse_args()
    asyncio.run(run(a.benches.split(","), a.n, a.model, a.model_path, a.label))
