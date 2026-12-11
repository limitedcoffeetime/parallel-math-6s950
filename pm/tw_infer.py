"""ThreadWeaver parallel inference on Tinker (port of ParallelBranchingController, threadweaver_rl).

Loop:
  1. sequential: decode from the current context until "</Outlines>" or end of turn.
  2. parse outline numbers from the last <Outlines> block.
  3. parallel: one request per outline n, prompt = context + "\\n<Thread>\\n{n}:", stop at "</Thread>".
     Each thread sees everything before it (incl. outlines) but not its siblings.
  4. join: context += "\\n<Thread>\\n1:" + t1 + "<Thread>\\n2:" + t2 + ... + "\\n"
     (the model writes </Parallel> itself in the next sequential phase). If a thread runs out of
     room, close with "\\n</Parallel>" and continue sequentially.
  5. repeat until end of turn (max 32 iterations).

Note: joined threads go back into the main context in full, so ThreadWeaver saves latency, not context.

Modes:
  parallel    the orchestrator above
  sequential  plain decoding of the fine-tuned model (it writes threads one after another itself)

Usage: uv run python -m pm.tw_infer --ckpt tinker://... --benches aime_2026,... --n 16 --mode parallel
"""

import argparse
import asyncio
import json
import re

from pm.common import RUNS, Sampler, grade, load_bench, split_thinking

CTX = 32768
SAFETY = 200
END = "<|im_end|>"
SUFFIX = " Let's think step by step and output the final answer within \\boxed{}."
OUTLINE_RE = re.compile(r"<Outline>\s*([0-9]+(?:\.[0-9]+)*)\s*:")


def user_msg(problem):
    return [{"role": "user", "content": problem.strip() + SUFFIX}]


async def run_parallel(s: Sampler, problem, idx, key):
    prompt = s.prompt_tokens(user_msg(problem))
    tok = s.tok
    text = ""
    gen = lat = prefill = 0
    blocks = threads = 0
    finished = False
    trunc = False

    def ctx(extra=""):
        return prompt + tok.encode(text + extra, add_special_tokens=False)

    for it in range(32):
        c = ctx()
        room = CTX - len(c) - SAFETY
        if room < 100:
            trunc = True
            break
        o = (await s.sample_tokens(c, 1, room, key_extra=f"{key}v2-{idx}-seq{it}", stop=["</Outlines>", END]))[0]
        gen += o["n_tokens"]; lat += o["n_tokens"]; prefill += len(c)
        seg = o["text"]
        if END in seg:
            text += seg.split(END)[0]
            finished = True
            break
        if "</Outlines>" not in seg:
            text += seg
            trunc = True  # hit length
            break
        # cut exactly at the stop string (a stop can arrive inside a longer token, e.g. ">\n")
        text += seg[: seg.index("</Outlines>") + len("</Outlines>")]
        block = text[text.rfind("<Outlines>"):]
        nums = list(dict.fromkeys(OUTLINE_RE.findall(block)))
        if not nums:
            continue
        blocks += 1
        threads += len(nums)
        jobs = []
        for n in nums:
            cn = ctx(f"\n<Thread>\n{n}:")
            room = CTX - len(cn) - SAFETY
            jobs.append((cn, room))
        if min(r for _, r in jobs) < 100:
            trunc = True
            break
        outs = await asyncio.gather(*[
            s.sample_tokens(cn, 1, room, key_extra=f"{key}v2-{idx}-it{it}-t{n}", stop=["</Thread>", END])
            for (cn, room), n in zip(jobs, nums)])
        outs = [x[0] for x in outs]
        gen += sum(x["n_tokens"] for x in outs)
        lat += max(x["n_tokens"] for x in outs)
        prefill += sum(len(cn) for cn, _ in jobs)
        joined, broke = "", False
        for i, (n, x) in enumerate(zip(nums, outs)):
            t = x["text"]
            if "</Thread>" in t:
                t = t[: t.index("</Thread>") + len("</Thread>")]
            else:
                if END in t:
                    t = t.split(END)[0]
                    broke = True
                t += "\n</Thread>"
                broke = broke or x["truncated"]
            joined += ("\n" if i == 0 else "") + f"<Thread>\n{n}:" + t
        text += joined + "\n"
        if broke:
            text += "</Parallel>\n"
    return {"text": text, "gen_tokens": gen, "latency_tokens": lat, "prefill_tokens": prefill,
            "blocks": blocks, "threads": threads, "finished": finished, "truncated": trunc}


async def run_sequential(s: Sampler, problem, idx, key):
    toks = s.prompt_tokens(user_msg(problem))
    o = (await s.sample_tokens(toks, 1, CTX - len(toks) - SAFETY, key_extra=f"{key}-{idx}-full"))[0]
    text = s.strip_text(o["text"])
    return {"text": text, "gen_tokens": o["n_tokens"], "latency_tokens": o["n_tokens"], "prefill_tokens": len(toks),
            "blocks": text.count("<Parallel>"), "threads": text.count("<Thread>"),
            "finished": not o["truncated"], "truncated": o["truncated"]}


def well_formed(text):
    """Structure check: balanced Parallel/Outlines/Thread tags and >=2 threads per block."""
    if text.count("<Parallel>") != text.count("</Parallel>"):
        return False
    for blk in re.findall(r"<Parallel>(.*?)</Parallel>", text, re.S):
        if blk.count("<Thread>") < 2 or blk.count("<Thread>") != blk.count("</Thread>") or "<Outlines>" not in blk:
            return False
    return True


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="tinker:// sampler path; empty = base Qwen3-8B")
    ap.add_argument("--label", required=True)
    ap.add_argument("--benches", default="aime_2026,hmmt_feb_2026,hmmt_nov_2025")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--mode", default="parallel", choices=["parallel", "sequential"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    s = Sampler("Qwen/Qwen3-8B", tag=f"tw_eval_{a.label}", max_concurrency=96, model_path=a.ckpt or None)
    fn = run_parallel if a.mode == "parallel" else run_sequential
    for b in a.benches.split(","):
        rows = load_bench(b)
        if a.limit:
            rows = rows[: a.limit]

        async def one(r):
            res = await asyncio.gather(*[fn(s, r["problem"], i, a.mode) for i in range(a.n)])
            samples = []
            for x in res:
                _, final = split_thinking(x["text"])
                ans, ok = grade(final or x["text"], r["answer"])
                samples.append({"answer": ans, "correct": ok, "n_tokens": x["gen_tokens"],
                                "latency_tokens": x["latency_tokens"], "prefill_tokens": x["prefill_tokens"],
                                "blocks": x["blocks"], "threads": x["threads"], "truncated": x["truncated"],
                                "well_formed": well_formed(x["text"]), "final": final[-3000:]})
            acc = sum(x["correct"] for x in samples) / len(samples)
            print(f"{a.label} {r['id']:22s} acc={acc:.2f} tok={sum(x['n_tokens'] for x in samples)/len(samples):7.0f} "
                  f"lat={sum(x['latency_tokens'] for x in samples)/len(samples):7.0f} blocks={sum(x['blocks'] for x in samples)/len(samples):.1f} "
                  f"usd={s.ledger.total():.2f}", flush=True)
            return {"id": r["id"], "gt": r["answer"], "samples": samples}

        out = await asyncio.gather(*[one(r) for r in rows])
        suffix = f"_limit{a.limit}" if a.limit else ""
        with open(RUNS / f"tw_{a.label}_{a.mode}_{b}{suffix}.jsonl", "w") as f:
            for x in out:
                f.write(json.dumps(x) + "\n")
        allS = [y for x in out for y in x["samples"]]
        print(f"== {a.label} {a.mode} {b}: acc={sum(y['correct'] for y in allS)/len(allS):.3f} "
              f"well_formed={sum(y['well_formed'] and y['blocks']>0 for y in allS)/len(allS):.3f} "
              f"tok={sum(y['n_tokens'] for y in allS)/len(allS):.0f} lat={sum(y['latency_tokens'] for y in allS)/len(allS):.0f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
