"""Reads the two ladder diagnostics of Nov 28 (jobs from slurm/diag_driver.sh). No GPU.

1. Ladder in the prompt (pm.ladder_prompt): unchanged Qwen3.5-9B on the 7 hard problems, 32 samples, 80,652 generated
   tokens allowed, with no ladder (runs/subproblem_round1/budget_base82_ids_*.jsonl), with the ladder's statements and
   answers in the prompt (runs/budget_base82_lad_a.jsonl), and with the role notes too (runs/budget_base82_lad_r.jsonl).
2. Top rungs: on each ladder's rungs that the unchanged model gets right under 90% of the time (16 samples each, the
   frontier model's answer as the key), the unchanged model (runs/budget_base82_sub_<x>.jsonl), that ladder's
   subproblem student (runs/budget_sp_<x>_ids_sub_<x>.jsonl) and the control fine-tuned on other contests with no
   subproblems (runs/budget_ttrl_pool_e5_ids_sub_<x>.jsonl). Rungs are split by what the student's training set held:
   examples with the right label, examples with a wrong label, or no examples at all.

Usage: uv run python -m pm.ladder_diag
"""

import json
import random
from math import comb

from pm.common import DATA, RUNS

HARD = ["hmmt_feb_2026/7", "aime_2026/15", "hmmt_feb_2026/20", "hmmt_nov_2025/28", "hmmt_nov_2025/10",
        "hmmt_feb_2026/33", "hmmt_feb_2026/18"]
STUDENTS = ["aime_2026_15", "hmmt_feb_2026_20", "hmmt_nov_2025_28", "hmmt_nov_2025_10", "hmmt_feb_2026_18"]


def rows(path):
    return {r["id"]: r["samples"] for r in map(json.loads, open(path))} if path.exists() else {}


def right(S):
    return sum(bool(s["correct"]) and not s["truncated"] for s in S)


def done(S):
    return sum(not s["truncated"] for s in S)


def fisher(a, n, b, m):
    """Two-sided Fisher exact test for a of n against b of m."""
    tot, k = n + m, a + b
    p = lambda x: comb(n, x) * comb(m, k - x) / comb(tot, k)
    p0 = p(a)
    return sum(p(x) for x in range(max(0, k - m), min(n, k) + 1) if p(x) <= p0 * (1 + 1e-9))


def boot(d, B=10000, seed=0):
    rng = random.Random(seed)
    m = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(B))
    return m[int(0.025 * B)], m[int(0.975 * B)]


ARMS = {"lad_a": "matching ladder, statements + answers", "lad_r": "matching ladder, + role notes",
        "lad_x": "ANOTHER problem's ladder (control)", "lad_q": "matching ladder, no answers",
        "lad_t": "top 8 rungs only, + answers"}


def vote(S):
    """Is the most common answer among the finished samples right? None when nothing finished."""
    fin = [s for s in S if not s["truncated"] and s["answer"] is not None]
    if not fin:
        return None
    top = max({str(s["answer"]) for s in fin}, key=lambda a: sum(str(s["answer"]) == a for s in fin))
    return any(s["correct"] for s in fin if str(s["answer"]) == top)


def part1():
    print("1. LADDER IN THE PROMPT (unchanged Qwen3.5-9B, 7 hard problems, 32 samples per problem, up to 80,652")
    print("   generated tokens). Cells: samples right of 32 (samples that finished); p = Fisher exact against no ladder.")
    base = {}
    for b in ("aime_2026", "hmmt_feb_2026", "hmmt_nov_2025"):
        base.update(rows(RUNS / "subproblem_round1" / f"budget_base82_ids_{b}.jsonl"))
    arms = {t: rows(RUNS / f"budget_base82_{t}.jsonl") for t in ARMS}
    arms = {t: A for t, A in arms.items() if A}
    print(f"   {'problem':18s} {'no ladder':>10s} " + " ".join(f"{t:>18s}" for t in arms))
    tot = {k: [0, 0, 0, 0, 0] for k in ["none", *arms]}

    def add(k, S):
        r = right(S)
        tot[k] = [tot[k][0] + r, tot[k][1] + len(S), tot[k][2] + done(S), tot[k][3] + (r > 0), tot[k][4] + bool(vote(S))]
        return r

    for pid in HARD:
        S = base[pid]
        line = f"   {pid:18s} {add('none', S):3d} ({done(S):2d} fin) "
        for t, A in arms.items():
            T = A[f"{t}/{pid.replace('/', '_')}"]
            line += f"{add(t, T):3d} ({done(T):2d} fin) p={fisher(right(T), len(T), right(S), len(S)):.2f} "
        print(line)
    print()
    for k, v in tot.items():
        print(f"   {ARMS.get(k, 'no ladder'):38s} {v[0]:3d} right of {v[1]} ({v[2]} finished); problems with at least one "
              f"right sample {v[3]} of 7; problems where the vote of 32 is right {v[4]} of 7")


def part2():
    print("\n2. TOP RUNGS (rungs the unchanged model gets right under 90% of the time; 16 samples per rung;")
    print("   key = the frontier model's answer). Share of samples right, per rung, then averaged over rungs.")
    cats = {"trained, right label": [], "trained, wrong label": [], "no training examples": []}
    for x in STUDENTS:
        meta = json.load(open(DATA / f"sp_{x}.json"))["problems"]
        base = rows(RUNS / f"budget_base82_sub_{x}.jsonl")
        stud = rows(RUNS / f"budget_sp_{x}_ids_sub_{x}.jsonl")
        ctl = rows(RUNS / f"budget_ttrl_pool_e5_ids_sub_{x}.jsonl")
        ids = sorted((k for k, v in meta.items() if v["base_acc"] < 0.9), key=lambda k: int(k.split("/")[1]))
        print(f"\n   {x}: student {'ok' if stud else 'NOT RUN YET'}, control {'ok' if ctl else 'NOT RUN YET'}")
        print(f"   {'rung':>5s} {'in training':>22s} {'unchanged':>10s} {'student':>8s} {'control':>8s}   finished (u/s/c)")
        for k in ids:
            v = meta[k]
            cat = ("no training examples" if v["train_examples"] == 0 else
                   "trained, right label" if v["label_correct"] else "trained, wrong label")
            f = lambda R: right(R[k]) / len(R[k]) if k in R else None
            g = lambda R: f"{done(R[k]):2d}" if k in R else " -"
            b, s, c = f(base), f(stud), f(ctl)
            cats[cat].append((b, s, c))
            show = lambda z: "   -" if z is None else f"{100 * z:3.0f}%"
            print(f"   {k.split('/')[1]:>5s} {cat + ' (' + str(v['train_examples']) + ')':>22s} {show(b):>10s} {show(s):>8s} "
                  f"{show(c):>8s}   {g(base)}/{g(stud)}/{g(ctl)} of 16")
    print("\n   By what the student's training set held (mean over rungs; 95% range by resampling rungs):")
    for cat, R in list(cats.items()) + [("all rungs", [r for R in cats.values() for r in R])]:
        full = [r for r in R if None not in r]
        line = f"   {cat:22s} {len(R):2d} rungs"
        if full:
            b, s, c = (100 * sum(r[i] for r in full) / len(full) for i in range(3))
            line += f": unchanged {b:.1f}%, student {s:.1f}%, control {c:.1f}%"
            for name, i, j in (("student - unchanged", 1, 0), ("control - unchanged", 2, 0), ("student - control", 1, 2)):
                d = [100 * (r[i] - r[j]) for r in full]
                lo, hi = boot(d)
                line += f"; {name} {sum(d) / len(d):+.1f} [{lo:+.1f}, {hi:+.1f}]"
        else:
            part = [r for r in R if r[1] is not None]
            if part:
                d = [100 * (r[1] - r[0]) for r in part]
                lo, hi = boot(d)
                line += f": student - unchanged {sum(d) / len(d):+.1f} [{lo:+.1f}, {hi:+.1f}] on {len(part)} rungs (control not in yet)"
        print(line)


if __name__ == "__main__":
    part1()
    part2()
