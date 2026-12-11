"""Longer thinking: does letting the model think past 64k tokens make it more accurate? (no GPU)

Reads what pm.longer wrote (runs/longer_{label}_{bench}.jsonl): the ordinary run's samples, with every sample that
was cut off at 64,268 generated tokens continued up to 129,804. The 64k and the longer numbers are the same samples,
so every difference is paired; intervals are 95% from a bootstrap over problems.

A sample counts at a limit only if it finished within it ("plain": still thinking = wrong). "forced" is s1's rule:
a sample still thinking at the limit is cut there and made to answer (at 64k from pm.budget_eval, same samples).
Accuracy is the mean over problems of the share of right samples. The vote and "some sample right" use all the
samples of a problem (--n of them in the ordinary run).

Also printed: what became of the cut-off samples, the tokens the extra room costs, the problems that gain or lose,
and the split by how the 32 earlier Tinker samples did (always / sometimes / never solved in 32).
Writes runs/longer_report_{label}.json. Usage: uv run python -m pm.longer_report --label base_vllm
"""

import argparse
import json
from pathlib import Path

from pm.budget_vote import groups, vote
from pm.common import RUNS
from pm.longer import BENCHES, OLD, PROMPT_ROOM
from pm.split_report import boot, mean


def load(d, pat):
    out = {}
    for b in BENCHES:
        f = Path(d) / pat.format(b)
        if f.exists():
            out.update({json.loads(l)["id"]: json.loads(l)["samples"] for l in open(f)})
    return out


def main(a):
    L = load(a.dir, f"longer_{a.label}_{{}}.jsonl")
    if not L:
        print("no results yet")
        return
    ids = sorted(L)
    long = max(a.ctx - PROMPT_ROOM, max(z["n_tokens"] for i in ids for z in L[i]))
    caps = [c for c in range(OLD + a.step, long, a.step)] + [long]
    B = load(a.dir, f"budget_{a.label}_{{}}.jsonl")  # forced answers at 64k, same samples in the same order
    f64 = None
    if all(i in B and len(B[i]) >= len(L[i]) and all(x["n_tokens"] == z["n_tokens64"] for x, z in zip(B[i], L[i])) for i in ids):
        f64 = {i: [bool(x["caps"][str(OLD)]["forced"]) for x in B[i]] for i in ids}
        fa64 = {i: [x["answer"] if x["caps"][str(OLD)]["done"] else x["caps"][str(OLD)].get("forced_answer") for x in B[i]] for i in ids}
    n = "/".join(str(x) for x in sorted({len(L[i]) for i in ids}))
    allz = [z for i in ids for z in L[i]]
    cut = [z for z in allz if z["cut64"]]
    print(f"{len(ids)} problems, {n} samples each ({len(allz)} samples); {len(cut)} were cut off at {OLD} tokens "
          f"({len(cut) / len(allz):.1%}) on {sum(any(z['cut64'] for z in L[i]) for i in ids)} problems\n")

    def done(z, c):  # finished within c generated tokens
        return not z["truncated"] and z["n_tokens"] <= c

    def per(f):
        return [mean([float(f(z)) for z in L[i]]) for i in ids]

    def line(name, new, old, pct=True):
        lo, hi = boot([y - x for x, y in zip(old, new)])
        s = 100 if pct else 1
        u = "%" if pct else ""
        print(f"  {name:50s} {mean(old) * s:6.1f}{u} -> {mean(new) * s:6.1f}{u}   {(mean(new) - mean(old)) * s:+5.1f} [{lo * s:+.1f}, {hi * s:+.1f}]")
        return {"old": mean(old), "new": mean(new), "diff": mean(new) - mean(old), "lo": lo, "hi": hi}

    out = {"problems": len(ids), "samples": len(allz), "cut_off": len(cut), "old_limit": OLD, "new_limit": long, "caps": {}}
    plain64 = per(lambda z: z["correct64"] and not z["cut64"])
    print(f"One sample, by the limit on its tokens (64k -> limit, difference with 95% interval):")
    for c in caps:
        k = f"{round((c + PROMPT_ROOM) / 1024)}k"
        r = line(f"finished and right, limit {k}", per(lambda z: z["correct"] and done(z, c)), plain64)
        out["caps"][str(c)] = {"plain": r, "finished": mean(per(lambda z: done(z, c)))}
    print(f"  share of samples finished: 64k {mean(per(lambda z: not z['cut64'])):.1%}, "
          + ", ".join(f"{round((c + PROMPT_ROOM) / 1024)}k {out['caps'][str(c)]['finished']:.1%}" for c in caps))
    if f64:
        out["forced"] = line(f"made to answer if unfinished ({round((long + PROMPT_ROOM) / 1024)}k vs 64k)",
                             per(lambda z: z["forced"]), [mean([float(x) for x in f64[i]]) for i in ids])
    out["graded_any"] = line("right, counting answers found in cut-off text", per(lambda z: z["correct"]), per(lambda z: z["correct64"]))

    # the vote and the ceiling over all the samples of a problem
    def votes(ans, right):
        v = []
        for i in ids:
            A = list(zip(ans(i), right(i)))
            g = groups(A)
            ok = {}
            for j, (_, r) in zip(g, A):
                if j is not None:
                    ok[j] = r
            v.append(vote(range(len(A)), g, ok))
        return v

    print(f"\nAll {n} samples of a problem together:")
    v64 = votes(lambda i: [z["answer64"] if not z["cut64"] else None for z in L[i]], lambda i: [z["correct64"] and not z["cut64"] for z in L[i]])
    v128 = votes(lambda i: [z["answer"] if not z["truncated"] else None for z in L[i]], lambda i: [z["correct"] and not z["truncated"] for z in L[i]])
    out["vote"] = line("majority vote (unfinished samples do not vote)", v128, v64)
    if f64:
        out["vote_forced"] = line("majority vote (unfinished samples made to answer)",
                                  votes(lambda i: [z["forced_answer"] for z in L[i]], lambda i: [z["forced"] for z in L[i]]),
                                  votes(lambda i: fa64[i], lambda i: f64[i]))
    any64 = [float(any(z["correct64"] and not z["cut64"] for z in L[i])) for i in ids]
    any128 = [float(any(z["correct"] and not z["truncated"] for z in L[i])) for i in ids]
    out["any"] = line("some sample right", any128, any64)

    # what became of the cut-off samples
    fr = sum(z["correct"] and not z["truncated"] for z in cut)
    fw = sum(not z["correct"] and not z["truncated"] for z in cut)
    st = sum(z["truncated"] for z in cut)
    out["fate"] = {"finished_right": fr, "finished_wrong": fw, "still_going": st,
                   "forced_right": sum(z["forced"] for z in cut if z["truncated"])}
    print(f"\nThe {len(cut)} cut-off samples, given room up to {long} tokens: finished right {fr} ({fr / max(len(cut), 1):.1%}), "
          f"finished wrong {fw} ({fw / max(len(cut), 1):.1%}), still thinking {st} ({st / max(len(cut), 1):.1%}"
          f"; made to answer, {out['fate']['forced_right']} of those right)")
    prev = OLD
    for c in caps:
        w = [z for z in cut if not z["truncated"] and prev < z["n_tokens"] <= c]
        print(f"  finished between {round((prev + PROMPT_ROOM) / 1024)}k and {round((c + PROMPT_ROOM) / 1024)}k: {len(w):3d}, right {sum(z['correct'] for z in w):3d}")
        prev = c
    t64, t128 = mean(per(lambda z: z["n_tokens64"])), mean(per(lambda z: z["n_tokens"]))
    new = sum(z["n_tokens"] - z["n_tokens64"] for z in cut)
    out["tokens"] = {"mean64": t64, "mean128": t128, "new_total": new}
    print(f"\nTokens per sample: {t64 / 1e3:.1f}k -> {t128 / 1e3:.1f}k ({t128 / t64 - 1:+.0%}); new tokens in all {new / 1e6:.2f}M")

    # problem by problem
    ch = [(i, sum(z["correct64"] and not z["cut64"] for z in L[i]), sum(z["correct"] and not z["truncated"] for z in L[i]),
           sum(z["cut64"] for z in L[i]), sum(z["truncated"] for z in L[i])) for i in ids]
    print(f"\nProblems where the count of right samples changed (of {n}):")
    for i, c0, c1, k0, k1 in ch:
        if c0 != c1:
            print(f"  {i:20s} right {c0} -> {c1}   cut off {k0} -> {k1}{'   first right sample' if c0 == 0 else ''}")
    out["problems_changed"] = {i: [c0, c1, k0, k1] for i, c0, c1, k0, k1 in ch if c0 != c1 or k0}

    # split by how the 32 Tinker samples did at 64k
    T = load(a.dir, "baseline_q35_{}.jsonl")
    if all(i in T for i in ids):
        c32 = {i: sum(bool(x["correct"]) for x in T[i]) for i in ids}
        print("\nBy how the 32 earlier samples of each problem did at 64k (one sample, finished and right):")
        for name, g in (("always solved", [i for i in ids if c32[i] == len(T[i])]),
                        ("sometimes solved", [i for i in ids if 0 < c32[i] < len(T[i])]),
                        ("never solved in 32", [i for i in ids if c32[i] == 0])):
            if not g:
                continue
            o = mean([mean([float(z["correct64"] and not z["cut64"]) for z in L[i]]) for i in g])
            w = mean([mean([float(z["correct"] and not z["truncated"]) for z in L[i]]) for i in g])
            k0 = sum(z["cut64"] for i in g for z in L[i])
            print(f"  {name:20s} {len(g):2d} problems   {o:6.1%} -> {w:6.1%}   cut off {k0} -> {sum(z['truncated'] for i in g for z in L[i])} "
                  f"of {sum(len(L[i]) for i in g)} samples")
            out.setdefault("groups", {})[name] = {"n": len(g), "old": o, "new": w}
            if c32[g[0]] == 0:
                for i in g:
                    z = L[i]
                    print(f"      {i:20s} cut off {sum(x['cut64'] for x in z)} -> {sum(x['truncated'] for x in z)}, "
                          f"finished right {sum(x['correct'] and not x['truncated'] for x in z)}, "
                          f"finished wrong {sum(not x['correct'] and not x['truncated'] for x in z)}")
    json.dump(out, open(RUNS / f"longer_report_{a.label}.json", "w"), indent=1)
    print(f"\nwrote runs/longer_report_{a.label}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="base_vllm")
    ap.add_argument("--dir", default=str(RUNS))
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--step", type=int, default=16384)
    a = ap.parse_args()
    main(a)
