"""ThreadWeaver replication analysis: fine-tuned model (parallel and sequential decoding) vs base Qwen3-8B.

Per set (main = 93 post-release problems, aime_2024 = paper's benchmark):
  per-sample accuracy, tokens, latency (critical-path tokens), self-parallelism, format rates;
  paired bootstrap CI over problems for the accuracy difference vs base;
  equal-token comparison: TW maj@k at k*tw_tokens vs base maj@k interpolated to the same tokens.

Usage: uv run python -m pm.tw_analyze
       uv run python -m pm.tw_analyze --labels student_rft,student_sdft_answer,student_sdft_team --out student_summary.json
"""

import argparse
import json
import random

from pm.analyze import interp, load_jsonl, maj_at_k
from pm.common import RUNS

SETS = {"main": ["hmmt_nov_2025", "aime_2026", "hmmt_feb_2026"], "aime_2024": ["aime_2024"]}
K = range(1, 17)


def load(prefix, benches):
    out = {}
    for b in benches:
        p = RUNS / f"{prefix}_{b}.jsonl"
        if p.exists():
            for x in load_jsonl(p):
                out[x["id"]] = x["samples"]
    return out


def boot(ids, f, n=2000, seed=0):
    rng = random.Random(seed)
    vals = sorted(sum(f(rng.choice(ids)) for _ in ids) / len(ids) for _ in range(n))
    return vals[int(0.025 * n)], vals[int(0.975 * n)]


def mean(xs):
    xs = list(xs)
    return sum(xs) / max(1, len(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="tw_ep8_parallel,tw_ep8_sequential,tw_ep4_parallel")
    ap.add_argument("--out", default="tw_summary.json")
    a = ap.parse_args()
    rng = random.Random(0)
    report = {}
    for sname, benches in SETS.items():
        base = load("baseline", benches)
        ids = sorted(base)
        bt = mean(s["n_tokens"] for i in ids for s in base[i])
        bmaj = {i: {k: maj_at_k(base[i], k, rng) for k in K} for i in ids}
        bcurve = {k: mean(bmaj[i][k] for i in ids) for k in K}
        bacc = {i: mean(s["correct"] for s in base[i]) for i in ids}
        print(f"\n=== {sname}: {len(ids)} problems ===")
        print(f"base      acc {mean(bacc.values()):.3f}  tok {bt:7.0f}  trunc {mean(s['truncated'] for i in ids for s in base[i]):.3f}"
              f"  maj@4 {bcurve[4]:.3f} maj@8 {bcurve[8]:.3f} maj@16 {bcurve[16]:.3f}")
        report[sname] = {"n": len(ids), "base": {"acc": mean(bacc.values()), "tok": bt, "maj": bcurve}}
        for label in a.labels.split(","):
            tw = load(label, benches)
            if set(tw) != set(ids):
                continue
            S = [s for i in ids for s in tw[i]]
            tacc = {i: mean(s["correct"] for s in tw[i]) for i in ids}
            tt = mean(s["n_tokens"] for s in S)
            lat = mean(s.get("latency_tokens", s["n_tokens"]) for s in S)
            wf = mean(s.get("well_formed", False) and s["blocks"] > 0 for s in S)
            used = mean(s.get("blocks", 0) > 0 for s in S)
            tr = mean(s["truncated"] for s in S)
            isw = lambda s: s.get("well_formed", False) and s.get("blocks", 0) > 0
            acc_wf = mean(s["correct"] for s in S if isw(s))
            acc_nwf = mean(s["correct"] for s in S if not isw(s))
            d = mean(tacc[i] - bacc[i] for i in ids)
            lo, hi = boot(ids, lambda i: tacc[i] - bacc[i])
            tmaj = {i: {k: maj_at_k(tw[i], k, rng) for k in K} for i in ids}
            tcurve = {k: mean(tmaj[i][k] for i in ids) for k in K}
            # equal tokens: TW maj@k vs base maj at k*tt/bt samples
            eq = {}
            for k in [1, 4, 8, 16]:
                kb = k * tt / bt
                gap_i = {i: tmaj[i][k] - interp(bmaj[i], kb) for i in ids}
                g = mean(gap_i.values())
                glo, ghi = boot(ids, lambda i: gap_i[i])
                eq[k] = {"tw_maj": tcurve[k], "base_k_equiv": kb, "base_maj_equal": interp(bcurve, kb), "gap": g, "ci": [glo, ghi]}
            print(f"{label:14s} acc {mean(tacc.values()):.3f} (vs base {d:+.3f} [{lo:+.3f},{hi:+.3f}])  tok {tt:7.0f}  lat {lat:7.0f}"
                  f"  self-par {tt/lat:.2f}x  uses-parallel {used:.3f} well-formed {wf:.3f}  trunc {tr:.3f}"
                  f"  acc|wf {acc_wf:.3f} acc|not {acc_nwf:.3f}")
            for k, e in eq.items():
                print(f"    maj@{k:<2d} {e['tw_maj']:.3f}  vs base maj@{e['base_k_equiv']:.2f} {e['base_maj_equal']:.3f}"
                      f"  gap {e['gap']:+.3f} [{e['ci'][0]:+.3f},{e['ci'][1]:+.3f}]")
            report[sname][label] = {"acc": mean(tacc.values()), "diff_vs_base": d, "ci": [lo, hi], "tok": tt,
                                    "latency": lat, "self_par": tt / lat, "uses_parallel": used, "well_formed": wf,
                                    "trunc": tr, "acc_wf": acc_wf, "acc_not_wf": acc_nwf, "maj": tcurve, "equal_tokens": eq}
    json.dump(report, open(RUNS / a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
