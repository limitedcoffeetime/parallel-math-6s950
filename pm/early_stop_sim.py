"""Early-stopped voting and answer length, simulated from samples already on disk (no GPU, no new generation).

Simulation 1: the unchanged model and the students under the same sampling policies (one sample, retry, stop when k
agree, vote of N), drawing the existing samples in many random orders without replacement.
Simulation 2: are long finished answers right less often than short ones (A: by length bucket; B: inside a problem;
C: does a token cap or a vote discount on long answers beat the uncapped policies at equal tokens)?

Rules used everywhere
  - an answer is what the result file's parser recorded (`answer`); a sample with no recorded answer gives no vote;
  - tokens = thinking plus answer of every sample drawn, a cut-off sample costs its full length;
  - stop when k agree, up to N: draw one sample at a time, stop as soon as one answer has k samples, return it;
    if N are drawn first, return the most common answer; a tie goes to the answer that appeared first in the draw
    order; no answer at all = wrong;
  - retry until one finishes, up to 8: return the first answer that appears;
  - 95% ranges resample whole problems (10,000 draws); the answer key is used for scoring only.
Usage: PM_BACKEND=vllm uv run python -m pm.early_stop_sim [sim1] [sim2] [partc]      (default: sim1 sim2)
PM_R sets the number of random draw orders per problem (default 3000; the Part C grid was run with 500).
"""

import json
import os
import random
import sys
from pathlib import Path

import numpy as np

from pm.common import RUNS, same

TEST = ["aime_2026", "hmmt_feb_2026", "hmmt_nov_2025"]
DEV = ["aime_2024", "aime_2025", "hmmt_feb_2025", "brumo_2025", "smt_2025", "cmimc_2025"]
R = int(os.environ.get("PM_R", 3000))  # random draw orders per problem
POL = [("one sample", (None, 1, True)), ("retry until one finishes, up to 8", (None, 8, True)),
       ("stop when 2 agree, up to 8", (2, 8, False)), ("vote of 8", (None, 8, False)),
       ("stop when 3 agree, up to 16", (3, 16, False)), ("vote of 16", (None, 16, False)),
       ("vote of 32", (None, 32, False))]
FAM = POL[:2] + [("stop when 2 agree, up to 4", (2, 4, False)), ("stop when 2 agree, up to 8", (2, 8, False)),
                 ("stop when 2 agree, up to 16", (2, 16, False)), ("stop when 3 agree, up to 8", (3, 8, False)),
                 ("stop when 3 agree, up to 16", (3, 16, False)), ("vote of 4", (None, 4, False)),
                 ("vote of 8", (None, 8, False)), ("vote of 16", (None, 16, False))]


def load(label, sets, at64=False):
    """id -> list of samples (ans, right, tok, fin). at64: read a 128k run as if the limit had been 64k."""
    out = {}
    for b in sets:
        for l in open(RUNS / f"{label}_{b}.jsonl"):
            x = json.loads(l)
            ss = []
            for s in x["samples"]:
                if at64:
                    ss.append(dict(ans=s.get("answer64") or None, right=bool(s["correct64"]), tok=s["n_tokens64"], fin=not s["cut64"]))
                else:
                    ss.append(dict(ans=s.get("answer") or None, right=bool(s["correct"]), tok=s["n_tokens"], fin=not s["truncated"]))
            out[x["id"]] = ss
    return out


def prep(ss, cap=None, disc=None):
    """Group equal answers. cap: a sample longer than cap is cut off at cap. disc=(c, w): answers longer than c weigh w."""
    g, reps, rg = [], [], []
    for s in ss:
        if s["ans"] is None or (cap and s["tok"] > cap):
            g.append(None)
            continue
        j = next((j for j, r in enumerate(reps) if same(s["ans"], r)), None)
        if j is None:
            reps.append(s["ans"])
            rg.append(s["right"])
            j = len(reps) - 1
        g.append(j)
    tok = [min(s["tok"], cap) if cap else s["tok"] for s in ss]
    w = [(disc[1] if s["tok"] > disc[0] else 1.0) for s in ss] if disc else None
    return g, rg, tok, w


def run(pp, order, k, maxn, first):
    g, rg, tok, w = pp
    cnt, seen, cost = {}, [], 0
    for j in order[:maxn]:
        cost += tok[j]
        a = g[j]
        if a is None:
            continue
        if first:
            return rg[a], cost
        cnt[a] = cnt.get(a, 0) + (w[j] if w else 1)
        if a not in seen:
            seen.append(a)
        if k and cnt[a] >= k:
            return rg[a], cost
    if not cnt:
        return False, cost
    top = max(cnt.values())
    return rg[next(a for a in seen if cnt[a] == top)], cost


_orders = {}


def orders(i, n):
    if (i, n) not in _orders:
        rng = random.Random(f"{i}/{n}")
        _orders[(i, n)] = [rng.sample(range(n), n) for _ in range(R)]
    return _orders[(i, n)]


def evaluate(P, ids, pols=POL, cap=None, disc=None):
    """policy name -> (accuracy per problem, tokens per problem), each averaged over R draw orders."""
    n = min(len(P[i]) for i in ids)
    out = {}
    PP = {i: prep(P[i], cap, disc) for i in ids}
    for nm, (k, m, f) in pols:
        if m > n:
            continue
        acc, cost = [], []
        for i in ids:
            a = c = 0
            for o in orders(i, len(P[i])):
                r, t = run(PP[i], o, k, m, f)
                a += r
                c += t
            acc.append(a / R)
            cost.append(c / R)
        out[nm] = (np.array(acc), np.array(cost))
    return out


def bidx(n, B=10000, seed=0):
    return np.random.default_rng(seed).integers(0, n, (B, n))


def rng95(v, idx=None):
    v = np.asarray(v, float)
    m = v[bidx(len(v)) if idx is None else idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def table(title, E, base=None):
    n = len(next(iter(E.values()))[0])
    print(f"\n{title}  (problems {n})")
    for nm, (a, c) in E.items():
        lo, hi = rng95(a)
        s = f"  {nm:36s} right {100 * a.mean():5.1f}% ({100 * lo:4.1f} to {100 * hi:4.1f})  tokens per problem {c.mean() / 1000:6.1f}k"
        if base and nm in base:
            d = a - base[nm][0]
            lo, hi = rng95(d)
            s += f"   vs unchanged, this policy: {100 * d.mean():+5.1f} ({100 * lo:+5.1f} to {100 * hi:+5.1f}), tokens x{c.mean() / base[nm][1].mean():.2f}"
        print(s)


def headline(name, E, base, refs):
    a, c = E["stop when 2 agree, up to 8"]
    for ref in refs:
        if ref not in base:
            continue
        b, cb = base[ref]
        d = a - b
        lo, hi = rng95(d)
        idx = bidx(len(a))
        rr = c[idx].mean(1) / cb[idx].mean(1)
        print(f"  {name}: stop when 2 agree (up to 8) {100 * a.mean():.1f}% at {c.mean() / 1000:.0f}k  vs unchanged {ref} {100 * b.mean():.1f}% at {cb.mean() / 1000:.0f}k:"
              f"  accuracy {100 * d.mean():+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f}), tokens x{c.mean() / cb.mean():.2f} ({np.percentile(rr, 2.5):.2f} to {np.percentile(rr, 97.5):.2f})")


def sim1():
    print("=" * 30, "SIMULATION 1: students under early-stopped voting, 64k limit")
    half = json.load(open(Path(__file__).parent.parent / "data" / "split_half.json"))["problems"]
    U = load("baseline_q35", TEST)
    ids = sorted(U)
    held = [i for i in ids if half[i]["half"] == "B"]
    Ud = load("budget_base_vllm", DEV)
    idd = sorted(Ud)
    EU, EUh, EUd = evaluate(U, ids), evaluate(U, held), evaluate(Ud, idd)
    table("UNCHANGED MODEL, 93 test problems, 32 samples per problem", EU)
    table("UNCHANGED MODEL, the 46 test problems held out from the vote student's training, 32 samples per problem", EUh)
    table("UNCHANGED MODEL, 213 other-contest problems, 16 samples per problem", EUd)
    heads = []
    for lab, name, n in (("budget_ttrl_r1_lr3", "VOTE STUDENT", 32), ("budget_ttrl_ctl", "NO-VOTE STUDENT", 32), ("budget_ttrl_pool_e5", "OTHER-CONTESTS STUDENT", 8)):
        S = load(lab, TEST)
        assert sorted(S) == ids
        E = evaluate(S, ids)
        table(f"{name}, 93 test problems, {n} samples per problem", E, EU)
        heads.append((f"{name}, 93 test problems", E, EU, ["vote of 8", "vote of 32"]))
        if lab == "budget_ttrl_r1_lr3":
            Eh = evaluate(S, held)
            table(f"{name}, the 46 held-out test problems, {n} samples per problem", Eh, EUh)
            heads.append((f"{name}, 46 held-out test problems", Eh, EUh, ["vote of 8", "vote of 32"]))
            Sd = load(lab, DEV)
            assert sorted(Sd) == idd
            Ed = evaluate(Sd, idd)
            table(f"{name}, 213 other-contest problems, 8 samples per problem (unchanged model: 16)", Ed, EUd)
            heads.append((f"{name}, 213 other-contest problems", Ed, EUd, ["vote of 8", "vote of 16"]))
    print("\nHEADLINE: each student's stop-when-2-agree against the unchanged model's votes")
    for h in heads:
        headline(*h)


EDGES = [0, 8, 16, 24, 32, 40, 48, 56, 65, 80, 96, 130]


def part_a(name, P):
    print(f"\n  A. {name}: finished samples right, by length")
    rows = [(s["tok"], s["right"], i) for i, ss in P.items() for s in ss if s["fin"]]
    for lo, hi in zip(EDGES, EDGES[1:]):
        b = [(r, i) for t, r, i in rows if lo * 1000 <= t < hi * 1000]
        if b:
            print(f"     {lo:3d}k to {hi:3d}k: right {100 * np.mean([r for r, _ in b]):5.1f}%   samples {len(b):5d}   problems {len({i for _, i in b}):3d}")
    allfin = np.mean([r for _, r, _ in rows])
    print(f"     all finished: right {100 * allfin:.1f}%  samples {len(rows)}  (of {sum(len(v) for v in P.values())} samples on {len(P)} problems)")


def auc(short, long_):
    """Chance a random member of `short` is shorter than a random member of `long_` (ties count half)."""
    s = 0.0
    for a in short:
        for b in long_:
            s += 1.0 if a < b else 0.5 if a == b else 0.0
    return s / (len(short) * len(long_))


def part_b(name, P):
    key, mode = [], []
    for i, ss in P.items():
        fin = [s for s in ss if s["fin"] and s["ans"] is not None]
        r, w = [s["tok"] for s in fin if s["right"]], [s["tok"] for s in fin if not s["right"]]
        if r and w:
            key.append(auc(r, w))
        g = prep(fin)[0]
        ag, dis = [], []
        for j, s in enumerate(fin):
            cnt = {}
            for k2, a in enumerate(g):
                if k2 != j:
                    cnt[a] = cnt.get(a, 0) + 1
            if not cnt:
                continue
            top = max(cnt.values())
            tops = [a for a, c in cnt.items() if c == top]
            if len(tops) > 1:
                continue
            (ag if g[j] == tops[0] else dis).append(s["tok"])
        if ag and dis:
            mode.append(auc(ag, dis))
    for what, v in (("right is shorter than wrong", key), ("agrees-with-the-others'-mode is shorter than disagrees", mode)):
        lo, hi = rng95(v)
        print(f"  B. {name}: chance that {what}: {np.mean(v):.3f} ({lo:.3f} to {hi:.3f})   problems {len(v)}")


def sim2():
    print("\n" + "=" * 30, "SIMULATION 2: answer length")
    sets = [("unchanged, 93 test problems, 64k limit, 32 samples", load("baseline_q35", TEST)),
            ("unchanged, 213 other-contest problems, 64k limit, 16 samples", load("budget_base_vllm", DEV)),
            ("unchanged, 93 test problems, 128k limit, 8 samples", load("longer_base_vllm", TEST)),
            ("vote student, 93 test problems, 64k limit, 32 samples", load("budget_ttrl_r1_lr3", TEST)),
            ("vote student, 93 test problems, 128k limit, 8 samples", load("longer_ttrl_r1_lr3", TEST))]
    for nm, P in sets:
        part_a(nm, P)
    print()
    for nm, P in sets:
        part_b(nm, P)
    print("\n  128k runs, descriptive: the same 8 samples per problem read at a 128k limit and at a 64k limit")
    for lab, nm in (("longer_base_vllm", "unchanged"), ("longer_ttrl_r1_lr3", "vote student")):
        P128, P64 = load(lab, TEST), load(lab, TEST, at64=True)
        ids = sorted(P128)
        pols = [p for p in POL if p[1][1] <= 8]
        E128, E64 = evaluate(P128, ids, pols), evaluate(P64, ids, pols)
        for p, _ in pols:
            d = E128[p][0] - E64[p][0]
            lo, hi = rng95(d)
            print(f"   {nm:12s} {p:36s} 64k: {100 * E64[p][0].mean():5.1f}% at {E64[p][1].mean() / 1000:6.1f}k   128k: {100 * E128[p][0].mean():5.1f}% at {E128[p][1].mean() / 1000:6.1f}k"
                  f"   diff {100 * d.mean():+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f}), tokens x{E128[p][1].mean() / E64[p][1].mean():.2f}")
    print("\n  The +5.2: continue against fresh restart, unchanged model, samples cut off at 64k in the 128k runs")
    L, Q = load("longer_base_vllm", TEST), load("baseline_q35", TEST)
    L64 = load("longer_base_vllm", TEST, at64=True)
    per = {}
    for i in L:
        c = [s["right"] for s, s64 in zip(L[i], L64[i]) if not s64["fin"]]
        if c:
            per[i] = (len(c), float(np.mean(c)), float(np.mean([s["right"] for s in Q[i]])))
    n = np.array([v[0] for v in per.values()], float)
    cont, fresh = np.array([v[1] for v in per.values()]), np.array([v[2] for v in per.values()])
    idx = bidx(len(n))
    wd = ((n * (cont - fresh))[idx].sum(1) / n[idx].sum(1))
    lo, hi = rng95(cont - fresh)
    print(f"   cut-off samples {int(n.sum())} on {len(n)} problems")
    print(f"   weighted by cut-off samples: continue {100 * (n * cont).sum() / n.sum():.1f}%, fresh {100 * (n * fresh).sum() / n.sum():.1f}%, difference {100 * (n * (cont - fresh)).sum() / n.sum():+.1f} ({100 * np.percentile(wd, 2.5):+.1f} to {100 * np.percentile(wd, 97.5):+.1f})")
    print(f"   each problem counted once:   continue {100 * cont.mean():.1f}%, fresh {100 * fresh.mean():.1f}%, difference {100 * (cont - fresh).mean():+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})")


def hull(T, A):
    """Upper convex hull of (tokens, accuracy) points, with (0, 0): what mixing two uncapped policies can reach."""
    pts = sorted(set([(0.0, 0.0)] + list(zip(T, A))))
    h = []
    for p in pts:
        while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) >= 0:
            h.pop()
        h.append(p)
    best = max(range(len(h)), key=lambda j: h[j][1])
    h = h[: best + 1]
    return np.array([p[0] for p in h]), np.array([p[1] for p in h])


def gain(Eu, a, c, idx=None):
    """Accuracy of a setting minus what the uncapped policies reach at the same tokens."""
    if idx is None:
        hx, hy = hull([v[1].mean() for v in Eu.values()], [v[0].mean() for v in Eu.values()])
        return a.mean() - np.interp(c.mean(), hx, hy)
    out = []
    for r in idx:
        hx, hy = hull([v[1][r].mean() for v in Eu.values()], [v[0][r].mean() for v in Eu.values()])
        out.append(a[r].mean() - np.interp(c[r].mean(), hx, hy))
    return np.percentile(out, 2.5), np.percentile(out, 97.5)


CAPS = [32000, 40000, 48000, 56000]
WS = [0.0, 0.25, 0.5]


def partc():
    print("\n" + "=" * 30, "PART C: token cap or vote discount on long answers, unchanged model, 64k runs")
    D, T = load("budget_base_vllm", DEV), load("baseline_q35", TEST)
    idd, idt = sorted(D), sorted(T)
    Eu = evaluate(D, idd, FAM)
    print(f"\n  213 other-contest problems, 16 samples per problem. Uncapped (limit 64k):")
    for nm, (a, c) in Eu.items():
        print(f"    {nm:36s} right {100 * a.mean():5.1f}%  tokens {c.mean() / 1000:6.1f}k")
    cand = []
    print("\n  (a) cap: a sample longer than c is cut off at c. Each cell: right %, tokens, and points above the uncapped policies at the same tokens")
    for cp in CAPS:
        E = evaluate(D, idd, FAM, cap=cp)
        print(f"   cap {cp // 1000}k")
        for nm, (a, c) in E.items():
            gn = gain(Eu, a, c)
            cand.append((gn, ("cap", cp, None), nm))
            print(f"    {nm:36s} right {100 * a.mean():5.1f}%  tokens {c.mean() / 1000:6.1f}k  vs uncapped at equal tokens {100 * gn:+5.1f}")
    print("\n  (b) discount: limit stays 64k, answers longer than c get vote weight w (voting policies only)")
    vot = [p for p in FAM if not p[1][2]]
    for cp in CAPS:
        for w in WS:
            E = evaluate(D, idd, vot, disc=(cp, w))
            print(f"   answers longer than {cp // 1000}k weigh {w}")
            for nm, (a, c) in E.items():
                gn = gain(Eu, a, c)
                cand.append((gn, ("disc", cp, w), nm))
                print(f"    {nm:36s} right {100 * a.mean():5.1f}%  tokens {c.mean() / 1000:6.1f}k  vs uncapped at equal tokens {100 * gn:+5.1f}")
    for kind in ("cap", "disc"):
        gn, (k, cp, w), nm = max(c for c in cand if c[1][0] == kind)
        pol = [p for p in FAM if p[0] == nm]
        kw = dict(cap=cp) if kind == "cap" else dict(disc=(cp, w))
        a, c = evaluate(D, idd, pol, **kw)[nm]
        lo, hi = gain(Eu, a, c, bidx(len(idd), 2000))
        desc = f"cap {cp // 1000}k" if kind == "cap" else f"answers longer than {cp // 1000}k weigh {w}"
        print(f"\n  PICKED on the 213 ({kind}): {desc}, {nm}: {100 * a.mean():.1f}% at {c.mean() / 1000:.1f}k, {100 * gn:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f}) above uncapped at equal tokens (best of {sum(1 for x in cand if x[1][0] == kind)} settings, so optimistic)")
        Et = evaluate(T, idt, FAM)
        a, c = evaluate(T, idt, pol, **kw)[nm]
        lo, hi = gain(Et, a, c, bidx(len(idt), 2000))
        print(f"  REPORTED ONCE on the 93 test problems (32 samples per problem): {100 * a.mean():.1f}% at {c.mean() / 1000:.1f}k, {100 * gain(Et, a, c):+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f}) above uncapped at equal tokens")
        print("   uncapped on the 93, for reference: " + "; ".join(f"{n2} {100 * v[0].mean():.1f}% at {v[1].mean() / 1000:.0f}k" for n2, v in Et.items()))


if __name__ == "__main__":
    what = sys.argv[1:] or ["sim1", "sim2"]
    for w in what:
        {"sim1": sim1, "sim2": sim2, "partc": partc}[w]()
