"""Longer thinking: let the samples that were cut off at our 64k limit keep going, up to 128k (GPU job).

The 64k limit is our own setting. The model card (huggingface.co/Qwen/Qwen3.5-9B) gives a 262,144-token context,
asks for at least 128K of it when the model thinks, and suggests 81,920 output tokens for competition math.

An ordinary sample that was cut off at the limit is the first 64k tokens of the sample the model would have written
with more room (same weights, same sampling settings), so continuing it from the cut is the same draw as sampling
with the larger limit, and costs only the new tokens. Samples that finished within 64k are unchanged.

For each problem this reads the ordinary run's samples from the cache (pm.baseline's exact call). It never resamples
them: if any are missing it stops before using the GPU. Every cut-off sample is continued until it ends or the total
reaches LONG tokens, then graded. One still unfinished at LONG also gets s1's forced answer, as in pm.budget_eval.

The continuation is sampled in pieces of --step tokens, each cached when it completes, so a job that is preempted or
runs out of time loses at most one piece per sample and a rerun picks up where it stopped. Sampling in pieces does
not change the draw: each token still depends only on the tokens before it.

Writes runs/longer_{label}_{bench}.jsonl; pm.longer_report compares 64k with 128k on the same samples.
Usage (GPU job; the server must allow the longer context):
  PM_SERVED=base_vllm PM_MAXLEN=131072 MAXSEQ=32 sbatch ... slurm/pm_job.sh pm.longer --label base_vllm --seqs 32
  --label base --n 32   the 32 Tinker samples per problem (cached under the model's own name)
  --dry                 only report what the cache holds and how many tokens the run could take (no server needed)
"""

import argparse
import asyncio
import contextlib
import json
import time

from pm.baseline import user_msg
from pm.common import CTX, RUNS, Sampler, grade, load_bench, split_thinking
from pm.short_data import ANSWER_PREFIX, MODEL

BENCHES = ["aime_2026", "hmmt_feb_2026", "hmmt_nov_2025"]
PROMPT_ROOM = 1268  # pm.baseline keeps this much of the context for the prompt
OLD = CTX[MODEL] - PROMPT_ROOM  # the ordinary run's limit on generated tokens (64,268)
ANSWER_MAX = 128  # tokens a forced answer may take


async def main(a):
    long = a.ctx - PROMPT_ROOM
    assert long > OLD
    s = Sampler(MODEL, tag=f"longer_{a.label}", max_concurrency=a.concurrency,
                model_path=None if a.label == "base" else a.label)
    end_think = s.tok.convert_tokens_to_ids("</think>")
    forced = s.tok.encode("\n</think>" + ANSWER_PREFIX, add_special_tokens=False)
    assert forced.count(end_think) == 1
    room = len(forced) + ANSWER_MAX
    stop = s.renderer.get_stop_sequences()
    assert stop and all(isinstance(t, int) for t in stop), stop

    # 1. everything comes from the cache; stop here if it does not hold the ordinary run
    work, missing = [], []
    for b in a.benches.split(","):
        rows = load_bench(b)
        for r in rows[: a.limit] if a.limit else rows:
            prompt, have = s.cached(user_msg(r["problem"]), OLD)
            assert len(prompt) <= PROMPT_ROOM, f"{r['id']}: prompt of {len(prompt)} tokens"
            if len(have) < a.n:
                missing.append(f"{r['id']} ({len(have)} of {a.n})")
            work.append((b, r, prompt, have[: a.n]))
    cut = [o for _, _, _, have in work for o in have if o["truncated"]]
    total = sum(len(have) for _, _, _, have in work)
    print(f"== {len(work)} problems, {total} cached samples at {OLD} tokens; {len(cut)} cut off ({len(cut) / max(total, 1):.1%}) "
          f"on {sum(any(o['truncated'] for o in have) for _, _, _, have in work)} problems; continuing them to {long} tokens "
          f"takes at most {sum(long - o['n_tokens'] for o in cut) / 1e6:.1f}M new tokens", flush=True)
    if missing:
        print(f"== the cache lacks the ordinary run for {len(missing)} problems: {', '.join(missing[:12])}", flush=True)
        raise SystemExit(1)
    if a.dry:
        return

    t0, new_tokens, left = time.time(), 0, len(cut)
    # Only as many samples in flight as the server runs at once, each one through all its pieces without a gap:
    # its next piece then starts on the tokens the server still holds for it, instead of reading them all again.
    gate = asyncio.Semaphore(a.seqs)

    async def one_sample(r, prompt, o, i):
        nonlocal new_tokens, left
        gt = r["answer"]
        gen = list(o["tokens"])
        _, final0 = split_thinking(s.strip_text(o["text"]))
        ans0, ok0 = grade(final0 or s.strip_text(o["text"]), gt)
        rec = {"i": i, "cut64": bool(o["truncated"]), "answer64": ans0, "correct64": ok0, "n_tokens64": len(gen)}
        still = bool(o["truncated"]) and gen[-1] not in stop
        async with gate if still else contextlib.nullcontext():
            while still and len(gen) < long:
                # the prompt of a piece holds everything before it, so pieces never share a cache entry
                seg = (await s.sample_tokens(prompt + gen, 1, min(a.step, long - len(gen)), key_extra=f"longer_{i}"))[0]
                gen = gen + list(seg["tokens"])
                new_tokens += seg["n_tokens"]
                still = gen[-1] not in stop
            # decode the whole sample again: the cut may have split a character
            text = s.strip_text(s.tok.decode(gen, skip_special_tokens=False))
            _, final = split_thinking(text)
            ans, ok = grade(final or text, gt)
            p = gen.index(end_think) if end_think in gen else None
            rec.update(answer=ans, correct=ok, n_tokens=len(gen), truncated=still, think_tokens=p, final=final[-600:],
                       forced=ok, forced_answer=ans)
            if still:  # s1's rule at the new limit: cut the thinking so everything fits, then make it answer
                c = min(len(gen) if p is None else p, long - room)
                seg = (await s.sample_tokens(prompt + gen[:c] + forced, 1, ANSWER_MAX, key_extra=f"force_{long}_{i}"))[0]
                ftext = ANSWER_PREFIX + s.strip_text(seg["text"])
                fa, fok = grade(ftext, gt)
                rec.update(forced=fok, forced_answer=fa, forced_text=ftext[:200])
        if o["truncated"]:
            left -= 1
            print(f"{r['id']:22s} sample {i:2d}  +{(len(gen) - rec['n_tokens64']) / 1e3:5.1f}k tokens  "
                  f"{'still going' if still else 'finished'}  {'right' if ok and not still else 'wrong' if not still else '-'}"
                  f"{'  forced ' + ('right' if rec['forced'] else 'wrong') if still else ''}"
                  f"   [{left} left, {new_tokens / 1e6:.2f}M new tokens in {(time.time() - t0) / 60:.0f} min]", flush=True)
        return rec

    async def one_problem(b, r, prompt, have):
        S = await asyncio.gather(*[one_sample(r, prompt, o, i) for i, o in enumerate(have)])
        return b, {"id": r["id"], "gt": r["answer"], "samples": S}

    out = await asyncio.gather(*[one_problem(*w) for w in work])
    for b in a.benches.split(","):
        res = [x for bb, x in out if bb == b]
        with open(RUNS / f"longer_{a.label}_{b}.jsonl", "w") as f:
            for x in res:
                f.write(json.dumps(x) + "\n")
        print(f"== wrote runs/longer_{a.label}_{b}.jsonl ({len(res)} problems)", flush=True)

    P = [x["samples"] for _, x in out]

    def m(f):  # mean over problems of the per-problem mean, as in pm.baseline
        return sum(sum(f(z) for z in p) / len(p) for p in P) / len(P)

    C = [z for p in P for z in p if z["cut64"]]
    print(f"\n== {len(P)} problems x {a.n} samples. One sample, finished and right: at {OLD} {m(lambda z: z['correct64'] and not z['cut64']):.1%}, "
          f"at {long} {m(lambda z: z['correct'] and not z['truncated']):.1%} (made to answer if unfinished: {m(lambda z: z['forced']):.1%})")
    if C:
        print(f"== of the {len(C)} cut-off samples: finished right {sum(z['correct'] and not z['truncated'] for z in C)}, "
              f"finished wrong {sum(not z['correct'] and not z['truncated'] for z in C)}, still going {sum(z['truncated'] for z in C)}; "
              f"new tokens {sum(z['n_tokens'] - z['n_tokens64'] for z in C) / 1e6:.2f}M; "
              f"mean length {m(lambda z: z['n_tokens64']) / 1e3:.1f}k -> {m(lambda z: z['n_tokens']) / 1e3:.1f}k", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="name the ordinary run is cached under (and the model is served as); "
                                                   "'base' = the model's own name (the Tinker samples)")
    ap.add_argument("--benches", default=",".join(BENCHES))
    ap.add_argument("--n", type=int, default=8, help="samples per problem in the ordinary run")
    ap.add_argument("--ctx", type=int, default=131072, help="context the server allows (--max-model-len)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N problems of each benchmark (test)")
    ap.add_argument("--dry", action="store_true", help="report what the cache holds, then stop")
    ap.add_argument("--step", type=int, default=16384, help="tokens per cached piece of a continuation")
    ap.add_argument("--seqs", type=int, default=32, help="samples continued at once; the server's --max-num-seqs (MAXSEQ)")
    ap.add_argument("--concurrency", type=int, default=512)
    asyncio.run(main(ap.parse_args()))
