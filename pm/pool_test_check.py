"""The pool student's test (8 samples x 93 problems, all unseen) against the unchanged model and the 3x student,
paired by problem. Intervals: 95%, resampling problems, 10,000 draws (the dashboard's rule)."""
import json
import random
import sys

from pm.budget_vote import groups, vote
from pm.common import DATA, RUNS

SETS = ["aime_2026", "hmmt_feb_2026", "hmmt_nov_2025"]
mean = lambda v: sum(v) / len(v)


def boot(d, seed=0, n=10000):
    rng = random.Random(seed)
    m = sorted(mean(rng.choices(d, k=len(d))) for _ in range(n))
    return m[int(0.025 * n)], m[int(0.975 * n) - 1]


def load(stem, sl=slice(None)):
    out = {}
    for b in SETS:
        for l in open(RUNS / f"{stem}_{b}.jsonl"):
            x = json.loads(l)
            out[x["id"]] = (b, x["samples"][sl])
    return out


half = {i: x["half"] for i, x in json.load(open(DATA / "split_half.json"))["problems"].items()}
name = sys.argv[1] if len(sys.argv) > 1 else "ttrl_pool"
St = load(f"budget_{name}")
ids = sorted(St)
assert len(ids) == 93
acc = lambda X, i: mean([float(bool(x["correct"])) for x in X[i][1]])
cut = lambda X, i: mean([float(bool(x["truncated"])) for x in X[i][1]])
tok = lambda X, i: mean([x["n_tokens"] for x in X[i][1]])


def vt(X, i, idx):
    smp = X[i][1]
    g = groups([(None if x["truncated"] else x["answer"], None) for x in smp])
    right = {}
    for k, x in enumerate(smp):
        if g[k] is not None:
            right.setdefault(g[k], bool(x["correct"]))
    return vote(idx, g, right)


def line(nm, b, s, k=100.0, unit=""):
    d = [y - x for x, y in zip(b, s)]
    lo, hi = boot(d)
    print(f"  {nm:40s} n={len(b):3d}  other {k * mean(b):6.1f}{unit}  {name} {k * mean(s):6.1f}{unit}  diff {k * mean(d):+5.1f} [{k * lo:+5.1f}, {k * hi:+5.1f}]")


print(f"{name}: samples per problem", sorted({len(St[i][1]) for i in ids}))
for other, O in (("unchanged, 8 samples (base_vllm)", load("budget_base_vllm")), ("unchanged, 32 samples (baseline_q35)", load("baseline_q35")),
                 ("3x student, 32 samples", load("budget_ttrl_r1_lr3")), ("3x student, first 8", load("budget_ttrl_r1_lr3", slice(0, 8))),
                 ("round 2, 8 samples", load("budget_ttrl_r2")), ("1x student, 8 samples", load("budget_ttrl_r1"))):
    print("AGAINST", other)
    line("one sample right, all 93", [acc(O, i) for i in ids], [acc(St, i) for i in ids])
    for h in "AB":
        I = [i for i in ids if half[i] == h]
        line(f"  half {h}", [acc(O, i) for i in I], [acc(St, i) for i in I])
    for b in SETS:
        I = [i for i in ids if St[i][0] == b]
        line(f"  {b}", [acc(O, i) for i in I], [acc(St, i) for i in I])
    line("cut off at the limit", [cut(O, i) for i in ids], [cut(St, i) for i in ids])
    line("tokens per sample", [tok(O, i) for i in ids], [tok(St, i) for i in ids], k=1e-3, unit="k")
    n = min(len(O[ids[0]][1]), 8)
    line(f"vote of {n} (other: its first {n})", [vt(O, i, range(n)) for i in ids], [vt(St, i, range(8)) for i in ids])
    fo = [x for i in ids for x in O[i][1] if not x["truncated"]]
    fs = [x for i in ids for x in St[i][1] if not x["truncated"]]
    print(f"  finished samples right: other {100 * mean([bool(x['correct']) for x in fo]):.1f}  {name} {100 * mean([bool(x['correct']) for x in fs]):.1f}")
