"""The other half of s1's budget forcing (arXiv 2501.19393, section 3.1): at the token limit, end the thinking and
make the model answer ("we enforce a maximum token count by simply appending the end-of-thinking token delimiter
and optionally 'Final Answer:'").

For each cached 64k baseline sample that ran out of room before answering, we keep its thinking (trimmed to leave
room), append </think> + "Final Answer: $\\boxed{" and let it write the answer. Samples that answered normally keep
their answer. Tells us how many of the 64k failures had the right answer in reach when they were cut off.

Writes runs/force_answer_q35_{bench}.jsonl. Usage: python -m pm.force_answer --n 8
"""

import argparse
import asyncio
import json

from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from pm.budget_force import BENCHES, MODEL, cache_file
from pm.common import CTX, RENDERER, RUNS, Sampler, grade, load_bench, split_thinking

ANSWER_ROOM = 160  # tokens kept free for the forced answer


async def main(a):
    tok = get_tokenizer(MODEL)
    rend = renderers.get_renderer(RENDERER[MODEL], tok)
    s = Sampler(MODEL, tag="q35_force_answer", max_concurrency=a.concurrency)
    end_think = tok.convert_tokens_to_ids("</think>")
    im_end = rend.get_stop_sequences()
    forced_prefix = "\n\nFinal Answer: $\\boxed{"
    forced = tok.encode(forced_prefix, add_special_tokens=False)

    async def one_sample(prompt, cached, gt, i):
        gen0 = cached["tokens"]
        text0 = s.strip_text(tok.decode(gen0, skip_special_tokens=False))
        _, final = split_thinking(text0)
        ans0, ok0 = grade(final or text0, gt)
        rec = {"answer0": ans0, "correct0": ok0, "n_tokens": len(gen0), "forced": False,
               "answer": ans0, "correct": ok0}
        if ans0 is not None and not cached["truncated"]:
            return rec
        # cut off before answering: keep the thinking, close it, force the answer
        think = gen0[: gen0.index(end_think)] if end_think in gen0 else gen0
        think = think[: CTX[MODEL] - len(prompt) - len(forced) - 1 - ANSWER_ROOM]
        seg = (await s.sample_tokens(prompt + think + [end_think] + forced, 1, ANSWER_ROOM - 8,
                                     key_extra=f"force_answer_{i}", stop=im_end))[0]
        text = forced_prefix + s.strip_text(tok.decode(seg["tokens"], skip_special_tokens=False))
        ans, ok = grade(text, gt)
        rec.update(forced=True, answer=ans, correct=ok, forced_text=text[:300])
        return rec

    for b in BENCHES:
        rows = load_bench(b)

        async def one_problem(r):
            prompt, f = cache_file(rend, r["problem"])
            cached = [json.loads(l) for l in open(f)][: a.n]
            res = await asyncio.gather(*[one_sample(prompt, c, r["answer"], i) for i, c in enumerate(cached)])
            nf = sum(x["forced"] for x in res)
            print(f"{r['id']:22s} before {sum(x['correct0'] for x in res)}/{len(res)}  after "
                  f"{sum(x['correct'] for x in res)}/{len(res)}  (forced {nf})", flush=True)
            return {"id": r["id"], "gt": r["answer"], "samples": res}

        out = await asyncio.gather(*[one_problem(r) for r in rows])
        with open(RUNS / f"force_answer_q35_{b}.jsonl", "w") as fh:
            for x in out:
                fh.write(json.dumps(x) + "\n")
        S = [z for x in out for z in x["samples"]]
        F = [z for z in S if z["forced"]]
        print(f"== {b}: pass@1 {sum(z['correct0'] for z in S)/len(S):.3f} -> {sum(z['correct'] for z in S)/len(S):.3f}"
              f"  forced {len(F)}, right after forcing {sum(z['correct'] for z in F)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8, help="cached samples per problem")
    ap.add_argument("--concurrency", type=int, default=64)
    asyncio.run(main(ap.parse_args()))
