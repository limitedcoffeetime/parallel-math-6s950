"""Thinking-budget distillation, step 6: one long sample, or several short ones and a vote? (no GPU; reads what
pm.budget_eval wrote)

Two ways to spend test-time tokens on one problem: let one sample think longer, or run k samples, cut each at a token
cap, make each answer (the forced answer pm.budget_eval recorded), and take the answer most of them agree on. For one
arm this prints, for every cap and every k from 1 to the number of samples per problem:
  - the vote's accuracy: the mean over problems of the share of k-sample subsets whose vote is right. Every subset is
    counted (no random draws); answers are grouped with pm.common.same; a tie between groups is split evenly, so a
    vote of two scores exactly what one sample does (when the two disagree it is a coin flip);
  - the tokens it costs: k x the mean tokens of one sample cut at that cap (samples that finish early cost less).
Then three comparisons, each with a 95% interval from a paired bootstrap over problems: the same budget split evenly
between 1, 2, 4 or 8 samples; one sample against the best vote that costs no more than the tokens it actually uses; and,
past one full sample, a vote over full-length samples against the best vote over shorter ones.
Writes runs/budget_vote.json (first label only).
Usage: PM_BACKEND=vllm uv run python -m pm.budget_vote [label ...]     (default: base_vllm)
"""

import json
import sys
from itertools import combinations

from pm.budget_eval import MAXTOK, cap_name
from pm.budget_stop import load
from pm.common import RUNS, same
from pm.split_report import boot, mean


def answers(samples, c):
    """One (answer, right) per sample at cap c: its own answer if it finished within c, else the forced one."""
    out = []
    for x in samples:
        k = x["caps"][str(c)]
        out.append((x["answer"] if k["done"] else k.get("forced_answer"), bool(k["forced"])))
    return out


def groups(A):
    """Group the answers that are the same value -> a group number per sample (None = no answer, never counted)."""
    g, reps = [], []
    for a, _ in A:
        if a is None:
            g.append(None)
            continue
        j = next((j for j, r in enumerate(reps) if same(a, r)), None)
        if j is None:
            reps.append(a)
            j = len(reps) - 1
        g.append(j)
    return g


def vote(idx, g, right):
    """Chance the vote over the samples idx is right: the largest group wins, ties split evenly."""
    n = {}
    for i in idx:
        if g[i] is not None:
            n[g[i]] = n.get(g[i], 0) + 1
    if not n:
        return 0.0
    top = max(n.values())
    win = [j for j in n if n[j] == top]
    return mean([float(right[j]) for j in win])


def report(label, write=False):
    rows = load(label)
    caps = sorted(int(c) for c in rows[0]["samples"][0]["caps"])
    N = min(len(r["samples"]) for r in rows)
    ks = list(range(1, N + 1))
    name = lambda c: "full (64k)" if c == MAXTOK else cap_name(c)
    print(f"== {label}: {len(rows)} problems, {N} samples each, caps {caps}")

    acc, tok, mixed = {}, {}, 0  # acc[(c, k)] = per-problem accuracy; tok[(c, k)] = mean total tokens
    for c in caps:
        per = {k: [] for k in ks}
        for r in rows:
            A = answers(r["samples"][:N], c)
            g = groups(A)
            right = {}
            for i, j in enumerate(g):
                if j is not None:
                    right.setdefault(j, []).append(A[i][1])
            mixed += sum(len(set(v)) > 1 for v in right.values())
            right = {j: mean([float(v) for v in vs]) >= 0.5 for j, vs in right.items()}
            for k in ks:
                per[k].append(mean([vote(idx, g, right) for idx in combinations(range(N), k)]))
        t = mean([x["caps"][str(c)]["forced_tokens"] for r in rows for x in r["samples"][:N]])
        for k in ks:
            acc[(c, k)], tok[(c, k)] = per[k], k * t
    if mixed:
        print(f"   {mixed} answer groups hold samples graded differently (scored by their majority)")

    show = [k for k in (1, 2, 3, 4, 6, 8) if k in ks]
    print("\n   accuracy of a vote over k samples, each cut at the cap and made to answer (tokens it costs)")
    print(f"   {'cap':>12s}" + "".join(f"{'k=' + str(k):>16s}" for k in show))
    for c in caps:
        print(f"   {name(c):>12s}" + "".join(f"{mean(acc[(c, k)]):9.3f} {tok[(c, k)] / 1e3:5.0f}k" for k in show))

    # at each total budget: the best single sample against the best vote (k >= 2) that costs no more
    one = [(tok[(c, 1)], c) for c in caps]
    out = {"label": label, "problems": len(rows), "caps": caps, "ks": ks,
           "accuracy": {str(c): {str(k): mean(acc[(c, k)]) for k in ks} for c in caps},
           "tokens": {str(c): {str(k): tok[(c, k)] for k in ks} for c in caps}, "budgets": []}
    print("\n   at the same total tokens: one sample cut at the cap, against the best vote that costs no more")
    for t1, c1 in one:
        fits = [(mean(acc[(c, k)]), c, k) for c in caps for k in ks if k >= 2 and tok[(c, k)] <= t1 * 1.02]
        if not fits:
            print(f"     {t1 / 1e3:5.1f}k: one sample at {name(c1)} {mean(acc[(c1, 1)]):.3f}; no vote fits")
            out["budgets"].append({"tokens": t1, "cap": c1, "one": mean(acc[(c1, 1)]), "vote": None})
            continue
        a, c, k = max(fits)
        d = [p - q for p, q in zip(acc[(c, k)], acc[(c1, 1)])]
        lo, hi = boot(d)
        print(f"     {t1 / 1e3:5.1f}k: one sample at {name(c1)} {mean(acc[(c1, 1)]):.3f}; best vote {k} x {name(c)} {a:.3f} "
              f"at {tok[(c, k)] / 1e3:.1f}k ({mean(d):+.3f}, {lo:+.3f} to {hi:+.3f})")
        out["budgets"].append({"tokens": t1, "cap": c1, "one": mean(acc[(c1, 1)]),
                               "vote": {"k": k, "cap": c, "accuracy": a, "tokens": tok[(c, k)], "diff": mean(d), "lo": lo, "hi": hi}})

    # the same nominal budget split evenly: one sample with all of it, or k samples with a k-th each
    nominal = {c: (65536 if c == MAXTOK else c) for c in caps}
    by_nominal = {v: c for c, v in nominal.items()}
    out["grid"] = []
    print("\n   the same budget split evenly (cap x samples): one sample, or k samples with a k-th each and a vote")
    for c1 in caps:
        splits = [(k, by_nominal[nominal[c1] // k]) for k in (2, 4, 8) if k in ks and nominal[c1] // k in by_nominal]
        if len(splits) < 3:
            continue
        a, k, c = max((mean(acc[(c, k)]), k, c) for k, c in splits)
        d = [p - q for p, q in zip(acc[(c1, 1)], acc[(c, k)])]
        lo, hi = boot(d)
        print(f"     {name(c1):>10s}: one sample {mean(acc[(c1, 1)]):.3f} ({tok[(c1, 1)] / 1e3:.1f}k used)"
              + "".join(f"; {k} x {name(c)} {mean(acc[(c, k)]):.3f} ({tok[(c, k)] / 1e3:.1f}k)" for k, c in splits)
              + f"; one sample - best split {mean(d):+.3f} ({lo:+.3f} to {hi:+.3f})")
        out["grid"].append({"budget": nominal[c1], "one": {"cap": c1, "accuracy": mean(acc[(c1, 1)]), "tokens": tok[(c1, 1)]},
                            "splits": [{"k": k, "cap": c, "accuracy": mean(acc[(c, k)]), "tokens": tok[(c, k)]} for k, c in splits],
                            "lead": {"diff": mean(d), "lo": lo, "hi": hi}})

    # past what one sample can use: votes over full-length samples against votes over more, shorter ones
    full = caps[-1]
    print("\n   past one full sample: a vote over k full-length samples, against the best vote over shorter ones that costs no more")
    out["beyond"] = []
    for k1 in ks[2:]:
        t1 = tok[(full, k1)]
        fits = [(mean(acc[(c, k)]), c, k) for c in caps[:-1] for k in ks if k >= 2 and tok[(c, k)] <= t1 * 1.02]
        if not fits:
            continue
        a, c, k = max(fits)
        d = [p - q for p, q in zip(acc[(c, k)], acc[(full, k1)])]
        lo, hi = boot(d)
        print(f"     {t1 / 1e3:5.0f}k: {k1} x {name(full)} {mean(acc[(full, k1)]):.3f}; best shorter vote {k} x {name(c)} {a:.3f} "
              f"at {tok[(c, k)] / 1e3:.0f}k ({mean(d):+.3f}, {lo:+.3f} to {hi:+.3f})")
        out["beyond"].append({"tokens": t1, "k": k1, "full": mean(acc[(full, k1)]),
                              "short": {"k": k, "cap": c, "accuracy": a, "tokens": tok[(c, k)], "diff": mean(d), "lo": lo, "hi": hi}})

    # what a vote adds to a full-length sample
    for k in sorted({4, N}):
        if k in ks:
            d = [p - q for p, q in zip(acc[(full, k)], acc[(full, 1)])]
            lo, hi = boot(d)
            print(f"   vote over {k} full-length samples - one full-length sample: {mean(d):+.3f} ({lo:+.3f} to {hi:+.3f}), "
                  f"at {tok[(full, k)] / tok[(full, 1)]:.0f}x the tokens")
            out.setdefault("vote_gain", {})[str(k)] = {"diff": mean(d), "lo": lo, "hi": hi, "accuracy": mean(acc[(full, k)]),
                                                       "tokens": tok[(full, k)]}
    if write:
        json.dump(out, open(RUNS / "budget_vote.json", "w"), indent=1)


if __name__ == "__main__":
    labels = sys.argv[1:] or ["base_vllm"]
    for i, label in enumerate(labels):
        report(label, write=i == 0)
