"""Thinking-budget distillation, step 5: when could the model have stopped? (no GPU; reads what pm.budget_eval wrote)

pm.budget_eval asked every sample for a forced answer at each token cap. From those answers, for one arm:
  - how often a sample cut at a cap is already right, split by whether it ends up right on its own;
  - whether a sample that is right at a cap stays right at every later cap;
  - an oracle stopping rule: stop at the first cap where the forced answer is right. It uses the answer key, so it is
    an upper bound on any real rule (and a rough one: the caps double each time);
  - a rule without the key: ask for the answer at each cap in turn and stop as soon as `need` answers in a row agree
    (pm.common.same), or the sample finishes on its own. Compared, with a paired bootstrap over problems, against
    letting every sample run to the full budget and forcing an answer from the ones that run out.
Usage: PM_BACKEND=vllm uv run python -m pm.budget_stop [label ...]     (default: base_vllm)
"""

import json
import sys

from pm.budget_eval import BENCHES
from pm.common import RUNS, same
from pm.split_report import boot, mean


def load(label):
    rows = []
    for b in BENCHES:
        rows += [json.loads(l) for l in open(RUNS / f"budget_{label}_{b}.jsonl")]
    return rows


def walk(x, caps, need, first=0):
    """The rule without the key on one sample -> (correct, tokens used, cap it stopped at). Probes start at caps[first]."""
    prev, run = None, 0
    for c in caps[first:]:
        k = x["caps"][str(c)]
        if k["done"]:
            return bool(x["correct"]), x["n_tokens"], c
        a = k.get("forced_answer")
        run = run + 1 if (prev is not None and same(a, prev)) else 1
        prev = a
        if run >= need:
            return bool(k["forced"]), k["forced_tokens"], c
    k = x["caps"][str(caps[-1])]
    return bool(k["forced"]), k["forced_tokens"], caps[-1]


def report(label):
    rows = load(label)
    caps = sorted(int(c) for c in rows[0]["samples"][0]["caps"])
    S = [x for r in rows for x in r["samples"]]
    full = [mean([bool(x["correct"]) for x in r["samples"]]) for r in rows]
    ff = [mean([x["caps"][str(caps[-1])]["forced"] for x in r["samples"]]) for r in rows]
    print(f"== {label}: {len(rows)} problems, {len(S)} samples, caps {caps}")
    print(f"   ordinary run: accuracy {mean(full):.3f} at {mean([x['n_tokens'] for x in S]) / 1e3:.1f}k tokens; "
          f"with a forced answer when it runs out: {mean(ff):.3f}")

    print("   a sample cut at the cap and made to answer:")
    for c in caps[:-1]:
        f = [x for x in S if not x["caps"][str(c)]["done"]]
        ok, bad = [x for x in f if x["correct"]], [x for x in f if not x["correct"]]
        sh = lambda G: f"{mean([x['caps'][str(c)]['forced'] for x in G]):.1%}" if G else "-"
        print(f"     {c:6d}: {len(f)} cut, right {sh(f)}; of the {len(ok)} that end up right on their own, right here {sh(ok)}; "
              f"of the {len(bad)} that end wrong or run out, right here {sh(bad)}")
    print("   right when forced at a cap -> still right at every later cap:")
    for c in caps[:-1]:
        f = [x for x in S if x["caps"][str(c)]["forced"]]
        if f:
            print(f"     {c:6d}: {len(f)} samples, {mean([all(x['caps'][str(d)]['forced'] for d in caps if d > c) for x in f]):.1%}")

    acc, tok, first_right, length = [], [], [], []
    for r in rows:
        a = []
        for x in r["samples"]:
            hit = next((c for c in caps if x["caps"][str(c)]["forced"]), None)
            a.append(hit is not None)
            tok.append(x["caps"][str(hit or caps[-1])]["forced_tokens"])
            if hit:
                first_right.append(x["caps"][str(hit)]["forced_tokens"])
                length.append(x["n_tokens"])
        acc.append(mean(a))
    print(f"   oracle (stop at the first cap with a right forced answer; uses the key): accuracy {mean(acc):.3f} at {mean(tok) / 1e3:.1f}k tokens")
    print(f"     {len(first_right)} of {len(S)} samples are ever right: first right at a mean {mean(first_right) / 1e3:.1f}k tokens, "
          f"ordinary length {mean(length) / 1e3:.1f}k")

    print("   rule without the key (stop when `need` forced answers in a row agree), against the forced answer at the full budget:")
    for first in range(0, 3):
        for need in (2, 3):
            W = [[walk(x, caps, need, first) for x in r["samples"]] for r in rows]
            a = [mean([w[0] for w in p]) for p in W]
            d = [p - q for p, q in zip(a, ff)]
            lo, hi = boot(d)
            print(f"     probes from {caps[first] // 1024}k, need {need}: accuracy {mean(a):.3f} at {mean([w[1] for p in W for w in p]) / 1e3:5.1f}k tokens "
                  f"({mean(d):+.3f}, {lo:+.3f} to {hi:+.3f})")


if __name__ == "__main__":
    for label in sys.argv[1:] or ["base_vllm"]:
        report(label)
