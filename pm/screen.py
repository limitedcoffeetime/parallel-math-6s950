"""Difficulty screen + topic labels for the RSA teacher pool (s1's difficulty and diversity inputs, arXiv 2501.19393
section 2.2, done with our own model instead of Qwen2.5-7B/32B + Claude).

Per problem in the pool (--pool, default data/aime_pool.jsonl):
  - 2 thinking-mode samples at 64k with exactly the RSA pilot's call (same cache key), so the teacher run later
    reuses them as the first 2 members of its initial population: nothing here is thrown away.
  - a topic label (MSC-style area, s1's diversity axis) from the same model with thinking switched off.

The keep rule needs no answer key ("keep"): a problem stays if the samples do not all give the same answer, or any
of them gave no answer or ran out of room. That is the set where RSA can add something, and RSA's own answer is the
training label there. The key, where the pool has one, is used only to audit the rule (pass rate, and "key_suspect":
the samples agree on an answer that isn't the key; we saw 4 such among 5 "unsolvable" Polaris problems).

Writes runs/{name}.jsonl (resumable).
Usage: python -m pm.screen --n 2
       python -m pm.screen --pool data/polaris_pool.jsonl --name screen_polaris_q35 --n 2
"""

import argparse
import asyncio
import json
import re

from pm.baseline import user_msg
from pm.common import DATA, ROOT, RUNS, Sampler, grade, same, split_thinking

MODEL = "Qwen/Qwen3.5-9B"
MAXTOK = 65536 - 1268  # same as pm.rsa_pilot / pm.baseline at 64k
TOPICS = ["Algebra (equations, polynomials, inequalities, logarithms)", "Number theory", "Counting and combinatorics",
          "Probability", "Plane geometry", "Solid geometry", "Trigonometry and complex numbers",
          "Sequences, series and functional equations"]
# Polaris is wider than AIME; the AIME list is left as it was so its labels (and cache) stay valid.
TOPICS_WIDE = TOPICS + ["Calculus and analysis", "Linear algebra and abstract algebra", "Other"]


def topic_q(topics):
    return ("Classify this competition math problem into exactly one area:\n" +
            "\n".join(f"{i + 1}. {t}" for i, t in enumerate(topics)) +
            "\n\nProblem:\n{p}\n\nReply with the number only.")


async def main(a):
    s = Sampler(MODEL, tag="q35_screen")
    s.sem = asyncio.Semaphore(256)
    pool = ROOT / a.pool if a.pool else DATA / "aime_pool.jsonl"
    rows = [json.loads(l) for l in open(pool)]
    topics = TOPICS if pool.name == "aime_pool.jsonl" else TOPICS_WIDE
    tq = topic_q(topics)
    if a.limit:
        rows = rows[: a.limit]
    out_f = RUNS / f"{a.name}.jsonl"
    done = {json.loads(l)["id"] for l in open(out_f)} if out_f.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} problems, {len(todo)} to do", flush=True)
    lock = asyncio.Lock()

    async def topic(r):
        o = (await s.chat([{"role": "user", "content": tq.format(p=r["problem"])}], n=1, max_tokens=8,
                          prefill="\n</think>\n\n", key_extra="topic", temperature=0.0))[0]
        m = re.search(r"\d+", o["text"])
        i = int(m.group()) - 1 if m else -1
        return topics[i] if 0 <= i < len(topics) else "unknown"

    async def one(r):
        outs, t = await asyncio.gather(s.chat(user_msg(r["problem"]), n=a.n, max_tokens=MAXTOK), topic(r))
        smp = []
        for o in outs:
            _, final = split_thinking(o["text"])
            ans, ok = grade(final or o["text"], r["answer"])
            smp.append({"answer": ans, "correct": ok, "n_tokens": o["n_tokens"], "truncated": o["truncated"]})
        answers = [x["answer"] for x in smp]
        agree = all(same(answers[0], b) for b in answers[1:]) and answers[0] is not None
        x = {"id": r["id"], "year": r.get("year"), "difficulty": r.get("difficulty"), "gt": r["answer"], "topic": t,
             "keep": not agree or any(z["truncated"] for z in smp),
             "acc": sum(z["correct"] for z in smp) / len(smp),
             "mean_tokens": sum(z["n_tokens"] for z in smp) / len(smp),
             "key_suspect": agree and not smp[0]["correct"],
             "samples": smp}
        async with lock:
            with open(out_f, "a") as f:
                f.write(json.dumps(x) + "\n")
        print(f"{x['id']:16s} {'KEEP' if x['keep'] else 'drop'} acc {x['acc']:.2f}  {x['mean_tokens'] / 1e3:5.1f}k tok  "
              f"{t[:28]}" + ("  KEY?" if x["key_suspect"] else ""), flush=True)

    await asyncio.gather(*[one(r) for r in todo])
    R = [json.loads(l) for l in open(out_f)]
    K = [r for r in R if r.get("keep", r["acc"] < 1)]
    D = [r for r in R if not r.get("keep", r["acc"] < 1)]
    print(f"== {len(R)} screened: kept without the key {len(K)} ({len(K) / len(R):.0%}), dropped {len(D)}; "
          f"mean {sum(r['mean_tokens'] for r in R) / len(R) / 1e3:.1f}k tokens per sample", flush=True)
    print(f"== audit with the key: mean acc {sum(r['acc'] for r in R) / len(R):.3f}; among dropped, samples agree "
          f"with the key in {sum(r['acc'] == 1 for r in D)} and with each other but not the key in "
          f"{sum(r['key_suspect'] for r in D)}; among kept, solved by all {sum(r['acc'] == 1 for r in K)}, by some "
          f"{sum(0 < r['acc'] < 1 for r in K)}, by none {sum(r['acc'] == 0 for r in K)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2, help="samples per problem")
    ap.add_argument("--limit", type=int, default=0, help="only the first N problems (test)")
    ap.add_argument("--name", default="screen_aime_q35")
    ap.add_argument("--pool", default="", help="pool file relative to the repo (default data/aime_pool.jsonl)")
    asyncio.run(main(ap.parse_args()))
