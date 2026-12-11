"""Split-half fine-tuning test, step 4: compare the student with the base model, both served by the same vLLM
setup and sampled the same way (pm.budget_eval --label split_a / --label base_vllm, whose ordinary samples are
pm.baseline's exact call; pm.baseline --label works too), on the half it was trained on (A) and the half it never
saw (B).

Per group of problems: accuracy of one ordinary sample (mean over problems of the share of correct samples), the
student - base difference with a 95% interval from a paired bootstrap over problems, tokens per sample and the
share of samples that ran out of room. For reference: the base model's 32 earlier samples per problem (Tinker) and
RSA's accuracy, which is the most the student could have learned from its labels.

Groups: each half; within A, the problems that gave training examples; within each half, the problems the base
model does not always solve (the only place accuracy can rise).

Then, per half, how long the student thinks against the base model and, when both runs come from pm.budget_eval,
the share of samples that finish within each token cap and the accuracy at each cap under both scoring rules (a
sample counts only if it finished within the cap / a sample cut at the cap is made to answer), each with the same
paired interval. These were not the pilot's stated test, so read them as observations.

Writes runs/split_report.json. Usage: uv run python -m pm.split_report
"""

import argparse
import json
import random
from pathlib import Path

from pm.common import DATA, RUNS

BENCHES = ["aime_2026", "hmmt_feb_2026", "hmmt_nov_2025"]


def load(d, label):
    """Samples per problem id, from pm.baseline (student_{label}_{bench}.jsonl) or else pm.budget_eval
    (budget_{label}_{bench}.jsonl); both record correct, n_tokens and truncated for every ordinary sample."""
    out = {}
    for b in BENCHES:
        f = next((f for f in (Path(d) / f"student_{label}_{b}.jsonl", Path(d) / f"budget_{label}_{b}.jsonl") if f.exists()), None)
        if f:
            out.update({json.loads(l)["id"]: json.loads(l)["samples"] for l in open(f)})
    return out


def acc(s):
    return sum(bool(x["correct"]) for x in s) / len(s)


def tok(s):
    return sum(x["n_tokens"] for x in s) / len(s)


def mean(v):
    return sum(v) / len(v)


def boot(d, seed=0, n=10000):
    """95% interval for the mean of per-problem differences d, resampling problems."""
    rng = random.Random(seed)
    m = sorted(mean(rng.choices(d, k=len(d))) for _ in range(n))
    return m[int(0.025 * n)], m[int(0.975 * n) - 1]


def paired(B, S, ids, f):
    """Base mean, student mean, student - base and its 95% interval for a per-sample quantity f."""
    b = [mean([float(f(x)) for x in B[i]]) for i in ids]
    s = [mean([float(f(x)) for x in S[i]]) for i in ids]
    lo, hi = boot([y - x for x, y in zip(b, s)])
    return {"base": mean(b), "student": mean(s), "diff": mean(s) - mean(b), "lo": lo, "hi": hi}


def main(a):
    P = json.load(open(DATA / "split_half.json"))["problems"]
    S, B = load(a.dir, a.student), load(a.dir, a.base)
    ids = sorted(i for i in P if i in S and i in B)
    missing = [b for b in BENCHES if not any(P[i]["bench"] == b for i in ids)]
    print(f"{len(ids)} of {len(P)} problems have both runs ({a.student}: {len(S)}, {a.base}: {len(B)})"
          + (f"; no results yet for {', '.join(missing)}" if missing else ""))
    if not ids:
        return
    groups = [("A (trained on)", lambda p: p["half"] == "A"),
              ("  A, gave training examples", lambda p: p["half"] == "A" and p["train_examples"] > 0),
              ("  A, base not always right", lambda p: p["half"] == "A" and p["base_acc"] < 1),
              ("B (never seen)", lambda p: p["half"] == "B"),
              ("  B, base not always right", lambda p: p["half"] == "B" and p["base_acc"] < 1),
              ("all", lambda p: True)]
    print(f"\n{'':30s} {'n':>3s}  {'base':>6s} {'student':>7s}  {'difference (95% interval)':>27s}   {'base x32':>8s} {'RSA':>6s}  "
          f"{'tokens: base':>12s} {'student':>8s}  {'cut off: base':>13s} {'student':>7s}")
    rep = {}
    for name, keep in groups:
        g = [i for i in ids if keep(P[i])]
        if not g:
            continue
        b, s = [acc(B[i]) for i in g], [acc(S[i]) for i in g]
        lo, hi = boot([x - y for x, y in zip(s, b)])
        r = {"n": len(g), "base": mean(b), "student": mean(s), "diff": mean(s) - mean(b), "lo": lo, "hi": hi,
             "base_32": mean([P[i]["base_acc"] for i in g]), "rsa": mean([P[i]["rsa_acc"] for i in g]),
             "tokens_base": mean([tok(B[i]) for i in g]), "tokens_student": mean([tok(S[i]) for i in g]),
             "cut_base": mean([mean([x["truncated"] for x in B[i]]) for i in g]),
             "cut_student": mean([mean([x["truncated"] for x in S[i]]) for i in g])}
        rep[name.strip()] = r
        print(f"{name:30s} {r['n']:3d}  {r['base']:6.3f} {r['student']:7.3f}  {r['diff']:+7.3f} ({lo:+.3f} to {hi:+.3f})   "
              f"{r['base_32']:8.3f} {r['rsa']:6.3f}  {r['tokens_base'] / 1e3:11.1f}k {r['tokens_student'] / 1e3:7.1f}k  "
              f"{r['cut_base']:13.1%} {r['cut_student']:7.1%}")
    n = {len(S[i]) for i in ids} | {len(B[i]) for i in ids}
    print(f"\nsamples per problem: {sorted(n)}. 'base' and 'student' are measured the same way in this run; "
          f"'base x32' is the earlier Tinker baseline (also used to balance the halves).")
    up = [i for i in ids if acc(S[i]) - acc(B[i]) >= 0.5]
    down = [i for i in ids if acc(S[i]) - acc(B[i]) <= -0.5]
    for label, L in (("up", up), ("down", down)):
        print(f"problems that moved {label} by half or more ({len(L)}): " +
              ", ".join(f"{i} [{P[i]['half']}] {acc(B[i]):.2f}->{acc(S[i]):.2f}" for i in L))

    # how long the student thinks and, when pm.budget_eval wrote both runs, what happens at each token cap
    caps = sorted(int(c) for c in S[ids[0]][0].get("caps", {}))
    if not all(str(c) in x.get("caps", {}) for i in ids for x in S[i] + B[i] for c in caps):
        caps = []
    show = lambda r, k, u: f"{r['base'] * k:5.1f}{u} -> {r['student'] * k:5.1f}{u} ({r['diff'] * k:+.1f}, {r['lo'] * k:+.1f} to {r['hi'] * k:+.1f})"
    length = {}
    print("\nlength and token caps: base -> student (difference, 95% interval over problems)")
    for name, keep in (groups[0], groups[3], groups[5]):
        g = [i for i in ids if keep(P[i])]
        if not g:
            continue
        L = length[name.strip()] = {"n": len(g), "tokens": paired(B, S, g, lambda x: x["n_tokens"]), "caps": {}}
        print(f"  {name.strip()}, {len(g)} problems: tokens per sample {show(L['tokens'], 1e-3, 'k')}")
        for c in caps:
            k = str(c)
            r = L["caps"][k] = {"finished": paired(B, S, g, lambda x: x["caps"][k]["done"]),
                                "plain": paired(B, S, g, lambda x: x["caps"][k]["plain"]),
                                "forced": paired(B, S, g, lambda x: x["caps"][k]["forced"])}
            print(f"    {'full' if c == caps[-1] else f'{c // 1024}k':>5s}  finished {show(r['finished'], 100, '%')}   right if it must finish "
                  f"{show(r['plain'], 100, '%')}   right if made to answer {show(r['forced'], 100, '%')}")
    json.dump({"student": a.student, "base": a.base, "groups": rep, "up": up, "down": down, "length": length},
              open(RUNS / "split_report.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="split_a")
    ap.add_argument("--base", default="base_vllm")
    ap.add_argument("--dir", default=str(RUNS), help="where the student_{label}_{bench}.jsonl files are")
    main(ap.parse_args())
