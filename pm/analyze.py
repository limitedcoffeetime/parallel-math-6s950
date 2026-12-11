"""Equal-compute comparison of every method against majority vote over independent samples.

For each benchmark set:
  baseline curve: maj@k and oracle pass@k for k = 1..16, at k * (mean tokens per sample).
  each method: accuracy and mean generated tokens per problem; the majority-vote accuracy at the
  same token budget (linear interpolation in k); paired bootstrap CI over problems of the gap.

Usage: uv run python -m pm.analyze [--benches ...]
"""

import argparse
import glob
import json
import math
import random
from collections import Counter

from pm.common import RUNS

MAIN = ["hmmt_nov_2025", "aime_2026", "hmmt_feb_2026"]


def load_jsonl(p):
    return [json.loads(l) for l in open(p)]


def maj_correct(samples, rng):
    vals = [s for s in samples if s["answer"] is not None]
    if not vals:
        return 0.0
    c = Counter(s["answer"] for s in vals)
    top = max(c.values())
    winners = [a for a in c if c[a] == top]
    w = rng.choice(winners)
    return float(next(s["correct"] for s in vals if s["answer"] == w))


def maj_at_k(samples, k, rng, draws=300):
    n = len(samples)
    if k >= n:
        return sum(maj_correct(samples, rng) for _ in range(20)) / 20
    return sum(maj_correct(rng.sample(samples, k), rng) for _ in range(draws)) / draws


def pass_at_k(samples, k):
    n, c = len(samples), sum(s["correct"] for s in samples)
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def interp(curve, x):
    """curve: dict k->value for integer k>=1; linear interpolation, clamp at ends."""
    ks = sorted(curve)
    if x <= ks[0]:
        return curve[ks[0]]
    if x >= ks[-1]:
        return curve[ks[-1]]
    lo = max(k for k in ks if k <= x)
    hi = min(k for k in ks if k >= x)
    if lo == hi:
        return curve[lo]
    return curve[lo] + (curve[hi] - curve[lo]) * (x - lo) / (hi - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benches", default=",".join(MAIN))
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="", help="model file prefix, e.g. q35_ for Qwen3.5-9B")
    ap.add_argument("--base_tag", default=None, help="compare against baseline_{base_tag}* (default: --tag)")
    a = ap.parse_args()
    a.out = a.out or str(RUNS / f"summary{('_' + a.tag.rstrip('_')) if a.tag else ''}.json")
    benches = a.benches.split(",")
    rng = random.Random(0)

    # ---- baseline per problem ----
    base = {}
    for b in benches:
        for x in load_jsonl(RUNS / f"baseline_{a.tag if a.base_tag is None else a.base_tag}{b}.jsonl"):
            base[x["id"]] = x
    ids = sorted(base)
    K = range(1, min(len(base[i]["samples"]) for i in ids) + 1)
    per_prob_maj = {i: {k: maj_at_k(base[i]["samples"], k, rng) for k in K} for i in ids}
    per_prob_pass = {i: {k: pass_at_k(base[i]["samples"], k) for k in K} for i in ids}
    tok_per_sample = sum(s["n_tokens"] for i in ids for s in base[i]["samples"]) / sum(len(base[i]["samples"]) for i in ids)
    trunc = sum(s["truncated"] for i in ids for s in base[i]["samples"]) / sum(len(base[i]["samples"]) for i in ids)
    curve_maj = {k: sum(per_prob_maj[i][k] for i in ids) / len(ids) for k in K}
    curve_pass = {k: sum(per_prob_pass[i][k] for i in ids) / len(ids) for k in K}
    hard = [i for i in ids if per_prob_maj[i][1] <= 0.5]

    print(f"Problems: {len(ids)} ({', '.join(benches)}); hard (pass@1<=0.5): {len(hard)}")
    print(f"Baseline: mean tokens/sample {tok_per_sample:.0f}, truncated {trunc:.1%}")
    print("k    maj@k   pass@k  tokens")
    for k in [k for k in [1, 2, 4, 5, 8, 12, 16, 20, 24, 32] if k in K]:
        print(f"{k:<4} {curve_maj[k]:.3f}   {curve_pass[k]:.3f}   {k*tok_per_sample:8.0f}")

    # ---- methods ----
    rows = []
    for p in sorted(glob.glob(str(RUNS / f"method_{a.tag}*.jsonl"))):
        stem = p.split("method_", 1)[1]
        if "_limit" in p or (not a.tag and stem.startswith("q35")):
            continue
        name, bench = None, None
        for b in benches:
            if p.endswith(f"_{b}.jsonl"):
                bench = b
                name = p.split(f"method_{a.tag}")[1][: -len(f"_{b}.jsonl")]
        if bench is None:
            continue
        for x in load_jsonl(p):
            rows.append((name, x))
            # RSA records each round; expose intermediate rounds as their own (cheaper) methods
            if x["runs"] and "steps" in x["runs"][0]:
                for st in range(1, len(x["runs"][0]["steps"]) - 1):
                    rows.append((f"{name}@round{st}", {"id": x["id"], "runs": [
                        {"correct": r["steps"][st]["maj_correct"], "gen_tokens": r["steps"][st]["gen_tokens"],
                         "latency_tokens": r["steps"][st]["latency_tokens"]} for r in x["runs"]]}))
    methods = sorted({n for n, _ in rows})
    summary = {"n_problems": len(ids), "tok_per_sample": tok_per_sample, "curve_maj": curve_maj,
               "curve_pass": curve_pass, "methods": {}}
    print("\nmethod                  n   acc    gen_tok  k_equiv  maj@equal  gap   95% CI          | hard: acc  maj   gap")
    for m in methods:
        mr = {x["id"]: x for n, x in rows if n == m}
        mids = [i for i in ids if i in mr]
        if len(mids) < len(ids):
            print(f"{m:22s} incomplete ({len(mids)}/{len(ids)})")
            continue
        acc_i = {i: sum(r["correct"] for r in mr[i]["runs"]) / len(mr[i]["runs"]) for i in mids}
        gen = sum(r["gen_tokens"] for i in mids for r in mr[i]["runs"]) / sum(len(mr[i]["runs"]) for i in mids)
        lat = sum(r["latency_tokens"] for i in mids for r in mr[i]["runs"]) / sum(len(mr[i]["runs"]) for i in mids)
        keq = gen / tok_per_sample
        maj_i = {i: interp(per_prob_maj[i], keq) for i in mids}
        acc = sum(acc_i.values()) / len(mids)
        mj = sum(maj_i.values()) / len(mids)
        diffs = [acc_i[i] - maj_i[i] for i in mids]
        boots = []
        for _ in range(4000):
            smp = [rng.choice(diffs) for _ in diffs]
            boots.append(sum(smp) / len(smp))
        boots.sort()
        lo, hi = boots[100], boots[3899]
        h_acc = sum(acc_i[i] for i in hard) / max(1, len(hard))
        h_maj = sum(maj_i[i] for i in hard) / max(1, len(hard))
        print(f"{m:22s} {len(mids):3d} {acc:.3f}  {gen:8.0f}  {keq:6.2f}   {mj:.3f}   {acc-mj:+.3f} [{lo:+.3f},{hi:+.3f}] | {h_acc:.3f} {h_maj:.3f} {h_acc-h_maj:+.3f}")
        summary["methods"][m] = {"acc": acc, "gen_tokens": gen, "latency_tokens": lat, "k_equiv": keq, "maj_equal": mj,
                                 "gap": acc - mj, "ci95": [lo, hi], "hard_acc": h_acc, "hard_maj": h_maj,
                                 "per_problem": acc_i}
    json.dump(summary, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
