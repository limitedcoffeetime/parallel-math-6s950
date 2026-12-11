"""The 3x student (8 samples) against the unchanged model (16 samples) on the 213 pool problems, paired by problem.
Intervals: 95%, resampling problems, 10,000 draws (the dashboard's rule). Reads result files only."""
import json
import random
import sys

from pm.budget_vote import groups, vote
from pm.common import RUNS

SETS = ["aime_2024", "aime_2025", "hmmt_feb_2025", "brumo_2025", "smt_2025", "cmimc_2025"]
mean = lambda v: sum(v) / len(v)


def boot(d, seed=0, n=10000):
    rng = random.Random(seed)
    m = sorted(mean(rng.choices(d, k=len(d))) for _ in range(n))
    return m[int(0.025 * n)], m[int(0.975 * n) - 1]


def load(label):
    out = {}
    for b in SETS:
        for l in open(RUNS / f"budget_{label}_{b}.jsonl"):
            x = json.loads(l)
            out[x["id"]] = (b, x["samples"])
    return out


B, St = load("base_vllm"), load(sys.argv[1] if len(sys.argv) > 1 else "ttrl_r1_lr3")
ids = sorted(B)
assert set(ids) == set(St) and len(ids) == 213, (len(B), len(St))
print("samples per problem: base", sorted({len(B[i][1]) for i in ids}), "student", sorted({len(St[i][1]) for i in ids}))


def line(name, b, s, pct=True, k=100.0, unit=""):
    d = [y - x for x, y in zip(b, s)]
    lo, hi = boot(d)
    print(f"  {name:44s} n={len(b):3d}  base {k * mean(b):6.1f}{unit}  student {k * mean(s):6.1f}{unit}  diff {k * mean(d):+5.1f} [{k * lo:+5.1f}, {k * hi:+5.1f}]")


acc = lambda X, i, sl=slice(None): mean([float(bool(x["correct"])) for x in X[i][1][sl]])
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


print("ALL 213 pool problems (the student trained on none of them)")
line("one sample right (base 16 samples)", [acc(B, i) for i in ids], [acc(St, i) for i in ids])
line("one sample right (base first 8 only)", [acc(B, i, slice(0, 8)) for i in ids], [acc(St, i) for i in ids])
line("one sample right (base last 8 only)", [acc(B, i, slice(8, 16)) for i in ids], [acc(St, i) for i in ids])
line("samples cut off at the limit", [cut(B, i) for i in ids], [cut(St, i) for i in ids])
line("tokens per sample (k)", [tok(B, i) for i in ids], [tok(St, i) for i in ids], k=1e-3, unit="k")
line("vote of 8 right (base: mean of its two 8s)", [mean([vt(B, i, range(0, 8)), vt(B, i, range(8, 16))]) for i in ids],
     [vt(St, i, range(8)) for i in ids])
line("any of 8 right (base: mean of its two 8s)",
     [mean([float(any(x["correct"] for x in B[i][1][:8])), float(any(x["correct"] for x in B[i][1][8:]))]) for i in ids],
     [float(any(x["correct"] for x in St[i][1])) for i in ids])
print(f"  base vote of 16 right: {100 * mean([vt(B, i, range(16)) for i in ids]):.1f}")
fb = [x for i in ids for x in B[i][1] if not x["truncated"]]
fs = [x for i in ids for x in St[i][1] if not x["truncated"]]
print(f"  finished samples that are right: base {100 * mean([bool(x['correct']) for x in fb]):.1f}  student {100 * mean([bool(x['correct']) for x in fs]):.1f}")
print("BY SET (one sample right)")
for b in SETS:
    I = [i for i in ids if B[i][0] == b]
    line(b, [acc(B, i) for i in I], [acc(St, i) for i in I])
print("BY HOW THE UNCHANGED MODEL DOES (one sample right)")
for name, f in (("base right on all 16", lambda a: a == 1), ("base right on some", lambda a: 0 < a < 1), ("base right on none", lambda a: a == 0)):
    I = [i for i in ids if f(acc(B, i))]
    line(name, [acc(B, i) for i in I], [acc(St, i) for i in I])
I = [i for i in ids if cut(B, i) > 0]
line("problems where base is ever cut off", [acc(B, i) for i in I], [acc(St, i) for i in I])
line("  ... their cut-off rate", [cut(B, i) for i in I], [cut(St, i) for i in I])
I = [i for i in ids if cut(B, i) == 0]
line("problems where base is never cut off", [acc(B, i) for i in I], [acc(St, i) for i in I])
print("EXTRA")
line("student vote of 8 vs base vote of 16", [vt(B, i, range(16)) for i in ids], [vt(St, i, range(8)) for i in ids])
tb, ts = sum(x["n_tokens"] for i in ids for x in B[i][1]) / 16, sum(x["n_tokens"] for i in ids for x in St[i][1]) / 8
print(f"  tokens for one sample on every problem: base {tb / 1e6:.2f}M  student {ts / 1e6:.2f}M ({100 * (ts / tb - 1):+.1f}%)")
print(f"  student tokens in all: {sum(x['n_tokens'] for i in ids for x in St[i][1]) / 1e6:.1f}M")
