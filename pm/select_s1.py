"""Pick the RSA teacher problems from the screen, following s1's selection (arXiv 2501.19393 section 2.2, App. C.4).

  Quality:    done in pm.aime_pool (formatting, missing figures, bad keys, eval overlap).
  Difficulty: s1 drops anything its judge models solve. Here: drop problems our own model solved in every screen
              sample (RSA can only add something where the model is inconsistent). Thinking length is s1's proxy
              for how hard a kept problem is.
  Diversity:  s1's Algorithm 1: pick a topic uniformly at random, then a problem from it with weight 2^-rank,
              rank 0 = longest thinking; repeat until the target size (or the pool runs out).
Problems where both samples agreed on an answer other than the key are kept but listed for a manual look.

Writes data/rsa_teacher_aime.jsonl (in selection order). Usage: python -m pm.select_s1 --target 1000
"""

import argparse
import json
import random
from collections import Counter, defaultdict

from pm.common import DATA, RUNS


def main(a):
    pool = {json.loads(l)["id"]: json.loads(l) for l in open(DATA / "aime_pool.jsonl")}
    S = [json.loads(l) for l in open(RUNS / f"{a.screen}.jsonl")]
    kept = [r for r in S if r["acc"] < 1]
    print(f"screened {len(S)}: solved every time {len(S) - len(kept)} (dropped), kept {len(kept)}")
    by = defaultdict(list)
    for r in kept:
        by[r["topic"]].append(r)
    for t in by:
        by[t].sort(key=lambda r: -r["mean_tokens"])
    rng, sel = random.Random(a.seed), []
    while len(sel) < a.target and by:
        t = rng.choice(sorted(by))
        q = by[t]
        i = rng.choices(range(len(q)), weights=[2.0 ** -k for k in range(len(q))])[0]
        sel.append(q.pop(i))
        if not q:
            del by[t]
    with open(DATA / f"{a.out}.jsonl", "w") as f:
        for r in sel:
            p = pool[r["id"]]
            f.write(json.dumps({"id": r["id"], "problem": p["problem"], "answer": p["answer"], "topic": r["topic"],
                                "screen_acc": r["acc"], "screen_tokens": r["mean_tokens"],
                                "key_suspect": r["key_suspect"]}) + "\n")
    print(f"selected {len(sel)} (target {a.target})")
    tc, ta = Counter(r["topic"] for r in S), Counter(r["topic"] for r in sel)
    for t in sorted(tc, key=lambda t: -tc[t]):
        print(f"  {t[:40]:40s} screened {tc[t]:4d}  selected {ta[t]:4d}")
    acc = Counter(r["acc"] for r in sel)
    print("selected by screen accuracy:", dict(sorted(acc.items())))
    sus = [r["id"] for r in sel if r["key_suspect"]]
    print(f"possible bad keys among selected ({len(sus)}):", " ".join(sus))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", default="screen_aime_q35")
    ap.add_argument("--target", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="rsa_teacher_aime")
    main(ap.parse_args())
