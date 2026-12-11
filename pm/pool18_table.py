"""Table for the 18 other-contest ladders: unchanged model vs 3x student (control) vs ladder student, each asked the
final problem alone (81,920 context, 32 samples). Usage: uv run python -m pm.pool18_table"""
import collections, json, os

C = "aime_2025_14 aime_2024_I_12 smt_2025_20 hmmt_feb_2025_20 smt_2025_43 smt_2025_8 hmmt_feb_2025_19 aime_2025_15 cmimc_2025_7 smt_2025_50 smt_2025_42".split()
D = "aime_2024_II_15 cmimc_2025_38 cmimc_2025_28 cmimc_2025_32 smt_2025_53 hmmt_feb_2025_18 hmmt_feb_2025_30".split()


def fin(x):
    if x == "aime_2024_II_15": return "aime_2024", "aime_2024/II-15"
    if x == "aime_2024_I_12": return "aime_2024", "aime_2024/I-12"
    b, i = x.rsplit("_", 1)
    return b, f"{b}/{i}"


def get(lab, b, pid):
    f = f"runs/budget_{lab}_ids_{b}.jsonl"
    if not os.path.exists(f): return None
    for l in open(f):
        r = json.loads(l)
        if r["id"] == pid:
            s = r["samples"]
            c = collections.Counter(str(z["answer"]) for z in s)
            return sum(bool(z["correct"]) for z in s), len(s), sum(not z["truncated"] for z in s), r["gt"], c.most_common(3)


for name, grp in (("NEVER-SOLVED by the unchanged model", C), ("RARELY solved", D)):
    print(name)
    tot = [0, 0, 0, 0]
    for x in grp:
        b, pid = fin(x)
        u, t, s = get("base82", b, pid), get("ttrl_r1_lr3", b, pid), get(f"sp2_{x}", b, pid)
        if s is None:
            print(f"  {pid:18s} unchanged {u[0]:2d} ({u[2]:2d})  3x {t[0]:2d} ({t[2]:2d})  ladder: not yet")
            continue
        tot = [tot[0] + u[0], tot[1] + t[0], tot[2] + s[0], tot[3] + 1]
        print(f"  {pid:18s} unchanged {u[0]:2d} ({u[2]:2d})  3x {t[0]:2d} ({t[2]:2d})  ladder {s[0]:2d} ({s[2]:2d})  key {str(s[3])[:20]}  ladder says {[(a[:18], n) for a, n in s[4]]}")
    print(f"  total over the {tot[3]} tested: unchanged {tot[0]}, 3x {tot[1]}, ladder {tot[2]} (each of {32 * tot[3]})")
