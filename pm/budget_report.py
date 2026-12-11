"""Thinking-budget distillation, step 4: does the student reach the same answers with less thinking?

Compares the arms pm.budget_eval wrote (runs/budget_{label}_{bench}.jsonl), all sampled the same way on vLLM:
  base     the base model, usual prompt                                    --base base_vllm
  brief    the base model told to think briefly                            --brief base_vllm_brief
  student  the model fine-tuned on short rewrites of its own long solves   --student short
at each token cap, scored two ways (see pm.budget_eval): plain (still running at the cap = wrong) and forced (cut at
the cap and made to answer). Accuracy is the mean over problems of the share of correct samples; differences come
with a 95% interval from a paired bootstrap over problems. The last cap is the full 64k budget, where the student is
expected to lose: it was trained to think less, not better.

Also printed: tokens actually used at each cap, the share of samples that finished within it, the accuracy of a
majority vote over k samples of each arm (what a short thinker's saved tokens buy when spent on more samples), and, as
a check that the two backends agree, the base model's 32 earlier Tinker samples per problem scored the plain way.
Arms with no results yet are left out. Writes runs/budget_report.json. Usage: uv run python -m pm.budget_report
"""

import argparse
import json
import random
from pathlib import Path

from pm.analyze import maj_at_k
from pm.budget_eval import BENCHES, MAXTOK, cap_name
from pm.common import RUNS
from pm.split_report import boot, mean


def load(d, label):
    out = {}
    for b in BENCHES:
        f = Path(d) / f"budget_{label}_{b}.jsonl"
        if f.exists():
            out.update({json.loads(l)["id"]: json.loads(l)["samples"] for l in open(f)})
    return out


def tinker_base(d):
    out = {}
    for b in BENCHES:
        f = Path(d) / f"baseline_q35_{b}.jsonl"
        if f.exists():
            out.update({json.loads(l)["id"]: json.loads(l)["samples"] for l in open(f)})
    return out


def main(a):
    arms = {n: load(a.dir, l) for n, l in (("base", a.base), ("brief", a.brief), ("student", a.student))}
    arms = {n: S for n, S in arms.items() if S}
    if not arms:
        print("no results yet")
        return
    ids = sorted(set.intersection(*[set(S) for S in arms.values()]))
    caps = sorted(int(c) for c in next(iter(arms[next(iter(arms))].values()))[0]["caps"])
    ns = {n: sorted({len(S[i]) for i in ids}) for n, S in arms.items()}
    print(f"{len(ids)} problems with every arm ({', '.join(f'{n}: {len(S)} problems, {ns[n]} samples each' for n, S in arms.items())})")
    names = {"base": "base", "brief": "base, told to be brief", "student": "student"}
    head = "".join(f"{cap_name(c) if c != MAXTOK else 'full (64k)':>26s}" for c in caps)

    def per(S, c, k):  # per-problem mean of field k at cap c
        return [mean([x["caps"][str(c)][k] for x in S[i]]) for i in ids]

    rep = {"problems": len(ids), "caps": caps, "arms": {}, "differences": {}}
    for k, title in (("plain", "accuracy, plain (still running at the cap = wrong)"),
                     ("forced", "accuracy, forced answer at the cap"),
                     ("done", "share of samples finished within the cap"),
                     ("tokens", "tokens used per sample, plain"),
                     ("forced_tokens", "tokens used per sample, forced")):
        print(f"\n{title}\n{'':30s}{head}")
        for n, S in arms.items():
            v = [mean(per(S, c, k)) for c in caps]
            rep["arms"].setdefault(n, {})[k] = dict(zip(map(str, caps), v))
            print(f"  {names[n]:28s}" + "".join(f"{x / 1e3:25.1f}k" if "tokens" in k else f"{x:26.3f}" for x in v))
        if k == "plain":
            T = tinker_base(a.dir)
            if all(i in T for i in ids):
                v = [mean([mean([x["correct"] and not x["truncated"] and x["n_tokens"] <= c for x in T[i]]) for i in ids])
                     for c in caps]
                rep["base_tinker_plain"] = dict(zip(map(str, caps), v))
                print(f"  {'base, Tinker (x32)':28s}" + "".join(f"{x:26.3f}" for x in v))

    pairs = [(x, y) for x, y in (("student", "base"), ("student", "brief"), ("brief", "base")) if x in arms and y in arms]
    if pairs:
        print(f"\ndifferences (95% interval)\n{'':30s}{head}")
    for x, y in pairs:
        for k in ("plain", "forced"):
            row = []
            for c in caps:
                d = [p - q for p, q in zip(per(arms[x], c, k), per(arms[y], c, k))]
                lo, hi = boot(d)
                row.append({"diff": mean(d), "lo": lo, "hi": hi})
            rep["differences"][f"{x} - {y}, {k}"] = dict(zip(map(str, caps), row))
            print(f"  {x + ' - ' + y + ', ' + k:28s}" + "".join(f"{r['diff']:+9.3f} ({r['lo']:+.3f} to {r['hi']:+.3f})" for r in row))
    if "student" in arms and "base" in arms:
        # the hardest comparison for the student: its ordinary output against the base model's forced answer
        row = []
        for c in caps:
            d = [p - q for p, q in zip(per(arms["student"], c, "plain"), per(arms["base"], c, "forced"))]
            lo, hi = boot(d)
            row.append({"diff": mean(d), "lo": lo, "hi": hi})
        rep["differences"]["student plain - base forced"] = dict(zip(map(str, caps), row))
        print(f"  {'student plain - base forced':28s}" + "".join(f"{r['diff']:+9.3f} ({r['lo']:+.3f} to {r['hi']:+.3f})" for r in row))

    print("\nlength of an ordinary sample (tokens, full budget)")
    for n, S in arms.items():
        L = sorted(x["n_tokens"] for i in ids for x in S[i])
        rep["arms"][n]["length"] = {"mean": mean(L), "median": L[len(L) // 2], "p90": L[int(0.9 * (len(L) - 1))]}
        print(f"  {names[n]:28s} mean {mean(L) / 1e3:5.1f}k   median {L[len(L) // 2] / 1e3:5.1f}k   p90 {L[int(0.9 * (len(L) - 1))] / 1e3:5.1f}k")

    # what the tokens a short thinker saves buy when they are spent on more samples and a vote
    print("\nmajority vote over k ordinary samples: accuracy, at k x the mean sample's tokens")
    rng = random.Random(0)
    for n, S in arms.items():
        m = mean([x["n_tokens"] for i in ids for x in S[i]])
        row = {k: mean([maj_at_k(S[i], k, rng) if k > 1 else mean([bool(x["correct"]) for x in S[i]]) for i in ids])
               for k in (1, 2, 4, 8)}
        rep["arms"][n]["vote"] = {str(k): {"accuracy": v, "tokens": k * m} for k, v in row.items()}
        print(f"  {names[n]:28s}" + "".join(f"   k={k}: {v:.3f} at {k * m / 1e3:5.1f}k" for k, v in row.items()))
    json.dump(rep, open(RUNS / "budget_report.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="base_vllm")
    ap.add_argument("--brief", default="base_vllm_brief")
    ap.add_argument("--student", default="short")
    ap.add_argument("--dir", default=str(RUNS), help="where the budget_{label}_{bench}.jsonl files are")
    main(ap.parse_args())
