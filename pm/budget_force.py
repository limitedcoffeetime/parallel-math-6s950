"""s1-style budget forcing (Muennighoff et al. 2025, arXiv 2501.19393) on Qwen3.5-9B, reusing cached samples.

Each cached 64k baseline sample is cut where it first closes its thinking (</think>). We append "Wait" and let
it keep thinking; to force W extensions we suppress the next </think> the same way W times, then let it finish
and answer. Nothing before the cut is regenerated, so the cost is the extra thinking plus one answer per level.
The context limit still applies: total generated tokens stay within the baseline's 64,268. A sample that already
hit the limit, or never closed its thinking, can't be extended and keeps its original answer.

Writes runs/bforce_q35_{bench}.jsonl: per problem, per sample, the graded answer at each level W = 0..max.
Usage: python -m pm.budget_force --n 16 --waits 2
"""

import argparse
import asyncio
import hashlib
import json

from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from pm.baseline import user_msg
from pm.common import CACHE, CTX, RENDERER, RUNS, SAMPLING, Sampler, grade, load_bench, split_thinking

MODEL = "Qwen/Qwen3.5-9B"
BENCHES = ["hmmt_nov_2025", "aime_2026", "hmmt_feb_2026"]


def cache_file(rend, problem):
    """The cache file holding the Tinker 64k baseline samples for this problem (same key as pm.baseline)."""
    toks = rend.build_generation_prompt(user_msg(problem)).to_ints()
    key = [MODEL, toks, SAMPLING[MODEL], CTX[MODEL] - 1268, str(rend.get_stop_sequences()), ""]
    h = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:24]
    return toks, CACHE / h[:2] / f"{h}.jsonl"


async def main(a):
    tok = get_tokenizer(MODEL)
    rend = renderers.get_renderer(RENDERER[MODEL], tok)
    s = Sampler(MODEL, tag="q35_bforce", max_concurrency=a.concurrency)
    end_think = tok.convert_tokens_to_ids("</think>")
    im_end = rend.get_stop_sequences()
    budget = CTX[MODEL] - 1268

    def wait_toks(gen):
        tail = tok.decode(gen[-4:])
        return tok.encode(("" if tail.endswith("\n") else "\n\n") + "Wait", add_special_tokens=False)

    def finish(text):
        _, final = split_thinking(text)
        return final

    async def one_sample(prompt, cached, gt, i):
        gen0 = cached["tokens"]
        levels = []
        orig_text = s.strip_text(tok.decode(gen0, skip_special_tokens=False))
        ans, ok = grade(finish(orig_text) or orig_text, gt)
        levels.append({"W": 0, "answer": ans, "correct": ok, "n_tokens": len(gen0), "extended": False})
        if end_think not in gen0 or cached["truncated"]:
            return levels + [dict(levels[0], W=w) for w in range(1, a.waits + 1)]
        think = gen0[: gen0.index(end_think)]  # thinking so far, without </think>
        for w in range(1, a.waits + 1):
            think = think + wait_toks(think)
            room = budget - len(think)
            if room < 256:
                levels.append(dict(levels[-1], W=w))
                continue
            # keep thinking until it tries to close its thinking again (or runs out of room)
            seg = (await s.sample_tokens(prompt + think, 1, room, key_extra=f"bforce_t{w}_{i}", stop=[end_think]))[0]
            think = think + [t for t in seg["tokens"] if t != end_think]
            room = budget - len(think) - 1
            if seg["truncated"] or room < 64:
                text = tok.decode(think)  # never closed its thinking: no answer
                levels.append({"W": w, "answer": None, "correct": False, "n_tokens": len(think), "extended": True})
                continue
            # now let it close the thinking and answer
            ansseg = (await s.sample_tokens(prompt + think + [end_think], 1, room, key_extra=f"bforce_a{w}_{i}",
                                            stop=im_end))[0]
            text = s.strip_text(tok.decode(ansseg["tokens"], skip_special_tokens=False))
            ans, ok = grade(text, gt)
            levels.append({"W": w, "answer": ans, "correct": ok, "n_tokens": len(think) + 1 + ansseg["n_tokens"],
                           "extended": True})
        return levels

    for b in BENCHES:
        rows = load_bench(b)

        async def one_problem(r):
            prompt, f = cache_file(rend, r["problem"])
            cached = [json.loads(l) for l in open(f)][: a.n]
            res = await asyncio.gather(*[one_sample(prompt, c, r["answer"], i) for i, c in enumerate(cached)])
            accs = [sum(x[w]["correct"] for x in res) / len(res) for w in range(a.waits + 1)]
            toks = [sum(x[w]["n_tokens"] for x in res) / len(res) for w in range(a.waits + 1)]
            print(f"{r['id']:22s} " + "  ".join(f"W{w}: {accs[w]:.2f}/{toks[w]/1e3:4.1f}k" for w in range(a.waits + 1)),
                  flush=True)
            return {"id": r["id"], "gt": r["answer"], "samples": res}

        out = await asyncio.gather(*[one_problem(r) for r in rows])
        with open(RUNS / f"bforce_q35_{b}.jsonl", "w") as fh:
            for x in out:
                fh.write(json.dumps(x) + "\n")
        for w in range(a.waits + 1):
            S = [x["samples"][i][w] for x in out for i in range(len(x["samples"]))]
            print(f"== {b} W={w}: pass@1 {sum(z['correct'] for z in S)/len(S):.3f}  "
                  f"mean tok {sum(z['n_tokens'] for z in S)/len(S):.0f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16, help="cached samples per problem to extend")
    ap.add_argument("--waits", type=int, default=2, help="max number of forced extensions")
    ap.add_argument("--concurrency", type=int, default=256)
    asyncio.run(main(ap.parse_args()))
