"""Subproblem round 2: put the ladder into the weights by training on what the model writes with the ladder in view.

Why (Nov 28-29 diagnostics, pm.ladder_diag): with a hard problem's 32 subproblems and their answers in the prompt
the unchanged Qwen3.5-9B gets 58 samples right of 224 on the 7 hard problems against 5 with no ladder, so the
ladders hold what it is missing. Round 1's students (fine-tuned on the model's own no-ladder samples that agreed
with its own vote) got 6 of 224: 74% of their examples came from subproblems the model already solved and the
hardest subproblems had no label or a wrong one.

Round 2 changes two things, both Claude's suggestions (not from the PI):
  1. The key for a subproblem is the frontier model's answer (data/sub_<x>.json), not the 9B's own vote.
  2. A hard subproblem k is sampled with subproblems 1..k-1 and their answers in the prompt, and the samples that
     reach the key become training examples for subproblem k asked ALONE (the prompt the student is trained on has
     no ladder). This is context distillation ("Learning by Distilling Context", arXiv 2209.15189; found by
     Claude): fine-tune the model to give, without the context, what it gives with it.
The final hard problem is never sampled or trained on here; it stays the test, asked with no ladder.

"Hard" subproblems of a ladder: those the unchanged model gets right under 90% of the time with no ladder
(data/sp_<x>.json, 16 samples) plus the top 8 (25-32), which carry most of the in-prompt gain (pm.ladder_prompt
lad_t: 45 of 224 with only those).

Step 1 (Mac):  uv run python -m pm.ladder_round2 prompts
               writes data/ctx_<x>.json, one benchmark file per ladder (rows = its hard subproblems with the easier
               ones in front; answer = the frontier model's answer for that subproblem).
Step 2 (GPU):  PM_SERVED=base82 PM_CTX=90112 PM_MAXLEN=90112 PM_MAXTOK=80652 ... slurm/pm_job.sh pm.budget_eval \
               --label base82 --benches ctx_<x>,... --n 32 --caps 32768        -> runs/budget_base82_ctx_<x>.jsonl
Step 3 (Mac):  PM_BACKEND=vllm PM_CTX=81920 uv run python -m pm.ladder_round2 files   (raw sample files to fetch)
               PM_BACKEND=vllm PM_CTX=81920 uv run python -m pm.ladder_round2 build
               writes runs/sp2_<x>/{train,probe}.jsonl and data/sp2_<x>.json (audit).
               Hard subproblems: up to --per_hard samples that reach the key, with-ladder samples first, topped up
               with the no-ladder samples (runs/budget_base82_sub_<x>.jsonl) that reach it.
               Other subproblems: --per_easy no-ladder samples that reach the key, so the whole ladder stays in.
               Probes for pm.train_lora: "A" = one held-out sample of trained subproblems, "B" = --hold easy
               subproblems kept out of training altogether.
Step 4 (GPU):  pm.train_lora --name sp2_<x> --data runs/sp2_<x>/train.jsonl --probe runs/sp2_<x>/probe.jsonl
               --epochs 5 --lr 3e-4 (round 1's recipe), then the final problem with no ladder:
               PM_ADAPTER=sp2_<x> PM_DTYPE=bf16 PM_CTX=81920 PM_MAXLEN=81920 ... pm.budget_eval --label sp2_<x>
               --benches <bench> --ids <bench>/<idx> --n 32 --caps 32768
"""

import argparse
import json
import random

from pm.common import DATA, RUNS
from pm.ladder_prompt import HARD, INTRO

MAXTOK = 80652  # generated tokens allowed in every 81,920-context run
NAMES = [p.replace("/", "_") for p in HARD]


def ladder(x):
    return sorted(json.load(open(DATA / f"sub_{x}.json")), key=lambda r: int(r["problem_idx"]))


def hard_rungs(x, top=8):
    n = len(ladder(x))
    f = DATA / f"sp_{x}.json"
    if f.exists():
        acc = {int(k.split("/")[1]): v["base_acc"] for k, v in json.load(open(f))["problems"].items()}
    else:  # a ladder that had no round 1 (the 18 other-contest problems): straight from its no-ladder results
        acc = {}
        for l in open(RUNS / f"budget_base82_sub_{x}.jsonl"):
            r = json.loads(l)
            acc[int(r["id"].split("/")[1])] = sum(bool(z["correct"]) for z in r["samples"]) / len(r["samples"])
        assert sorted(acc) == list(range(1, n + 1)), x
    return sorted({k for k, v in acc.items() if v < 0.9} | set(range(n - top + 1, n + 1)))


def ctx_row(subs, k):
    """Subproblem k (1-based) as the final problem, with subproblems 1..k-1 and their answers in front."""
    parts = [INTRO.format(n=k - 1)]
    parts += [f"Warm-up {j}. {r['problem'].strip()}\nAnswer: {r['answer']}" for j, r in enumerate(subs[: k - 1], 1)]
    parts.append("Final problem. " + subs[k - 1]["problem"].strip())
    return {"problem_idx": str(k), "problem": "\n\n".join(parts), "answer": str(subs[k - 1]["answer"])}


def prompts(a):
    tot = 0
    for x in NAMES:
        subs, H = ladder(x), hard_rungs(x)
        assert [int(r["problem_idx"]) for r in subs] == list(range(1, len(subs) + 1)) and H[0] > 1, x
        json.dump([ctx_row(subs, k) for k in H], open(DATA / f"ctx_{x}.json", "w"), indent=1, ensure_ascii=False)
        tot += len(H)
        print(f"data/ctx_{x}.json: {len(H)} hard subproblems {H}")
    print(f"{tot} prompts in all; at 32 samples each, {32 * tot} samples")


def load(a):
    """Per ladder: every subproblem's no-ladder prompt tokens and, for both arms, its cached samples with results."""
    from pm.baseline import user_msg
    from pm.common import CTX, Sampler, load_bench
    from pm.split_half import MODEL

    assert CTX[MODEL] - 1268 == MAXTOK, "run with PM_CTX=81920 so the cache keys match the 81,920-context runs"
    s = Sampler(MODEL, tag="ladder_round2", model_path="base82")
    stop = s.renderer.get_stop_sequences()[0]
    out = {}
    for x in NAMES:
        H, R = set(hard_rungs(x)), {}
        res = {arm: {json.loads(l)["id"]: json.loads(l)["samples"] for l in open(f)} if (f := RUNS / f"budget_base82_{arm}_{x}.jsonl").exists() else {}
               for arm in ("sub", "ctx")}
        ctx = {r["id"]: r for r in load_bench(f"ctx_{x}")}
        for r in load_bench(f"sub_{x}"):
            k = int(r["problem_idx"])
            toks, have = s.cached(user_msg(r["problem"]), MAXTOK)
            arms = {"sub": (s._cache_file(toks, {**_params(s)}, MAXTOK, s.renderer.get_stop_sequences(), ""), have,
                            res["sub"].get(r["id"], []))}
            if k in H:
                c = ctx[f"ctx_{x}/{k}"]
                assert c["answer"] == r["answer"]
                ctoks, chave = s.cached(user_msg(c["problem"]), MAXTOK)
                arms["ctx"] = (s._cache_file(ctoks, {**_params(s)}, MAXTOK, s.renderer.get_stop_sequences(), ""), chave,
                               res["ctx"].get(c["id"], []))
            R[k] = {"id": r["id"], "hard": k in H, "toks": toks, "arms": arms}
        out[x] = R
    return out, stop


def _params(s):
    from pm.common import DEFAULT_SAMPLING, SAMPLING

    return SAMPLING.get(s.model, DEFAULT_SAMPLING)


def files(a):
    """The raw sample files the build needs that are not on this machine yet (paths relative to runs/raw)."""
    L, _ = load(a)
    miss = [f"{f.parent.name}/{f.name}" for R in L.values() for p in R.values() for f, _, _ in p["arms"].values() if not f.exists()]
    print("\n".join(miss))


def build(a):
    L, stop = load(a)
    for x in NAMES:
        # a ladder whose with-ladder results are not here yet must not be built from no-ladder samples alone
        assert a.no_ctx or (RUNS / f"budget_base82_ctx_{x}.jsonl").exists(), f"no with-ladder results for {x} yet (--only?)"
        R, train, probe, audit = L[x], [], [], {}
        easy = sorted(k for k, p in R.items() if not p["hard"])
        random.Random(f"{a.seed}/{x}/hold").shuffle(easy)
        held_out = set(easy[: a.hold])
        C = {}
        for k, p in sorted(R.items()):
            order = []
            for arm in ("ctx", "sub"):  # with-ladder samples first
                if arm not in p["arms"] or (arm == "ctx" and a.no_ctx):
                    continue
                f, have, smp = p["arms"][arm]
                assert smp and len(have) >= len(smp) and all(h["n_tokens"] == z["n_tokens"] for h, z in zip(have, smp)), (p["id"], arm)
                ok = [i for i, z in enumerate(smp) if z["correct"] and not z["truncated"]
                      and len(p["toks"]) + z["n_tokens"] <= a.max_len]
                assert all(have[i]["tokens"][-1] == stop for i in ok), (p["id"], arm)
                random.Random(f"{a.seed}/{p['id']}/{arm}").shuffle(ok)
                order += [(arm, i) for i in ok]
            C[k] = order
        ex = lambda k, arm, i: {"id": R[k]["id"], "arm": arm, "sample": i, "prompt_ids": R[k]["toks"],
                                "completion_ids": R[k]["arms"][arm][1][i]["tokens"]}
        short = {k: next((c for c in C[k] if len(R[k]["arms"][c[0]][1][c[1]]["tokens"]) <= a.probe_len), None) for k in R}
        # probe A: one held-out sample from n_probe trained subproblems that have a sample to spare
        pa = sorted(k for k in R if k not in held_out and short[k] and len(C[k]) > 1)
        random.Random(f"{a.seed}/{x}/probe").shuffle(pa)
        pa = set(pa[: a.n_probe])
        for k, p in sorted(R.items()):
            use = []
            if k in held_out:
                if short[k]:
                    probe.append({**ex(k, *short[k]), "half": "B"})
            else:
                if k in pa:
                    probe.append({**ex(k, *short[k]), "half": "A"})
                use = [c for c in C[k] if not (k in pa and c == short[k])][: a.per_hard if p["hard"] else a.per_easy]
                train += [ex(k, *c) for c in use]
            S = {arm: p["arms"][arm][2] for arm in p["arms"]}
            audit[p["id"]] = {"hard": p["hard"], "held_out": k in held_out,
                              **{f"{arm}_right": sum(bool(z["correct"]) and not z["truncated"] for z in S[arm]) for arm in S},
                              **{f"{arm}_samples": len(S[arm]) for arm in S},
                              "train_ctx": sum(c[0] == "ctx" for c in use), "train_sub": sum(c[0] == "sub" for c in use)}
        out = RUNS / f"{a.prefix}_{x}"
        out.mkdir(exist_ok=True)
        for name, rows in (("train", train), ("probe", probe)):
            with open(out / f"{name}.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        json.dump({"seed": a.seed, "per_hard": a.per_hard, "per_easy": a.per_easy, "hold": a.hold, "max_len": a.max_len,
                   "problems": audit}, open(DATA / f"{a.prefix}_{x}.json", "w"), indent=1)
        Hh = [v for v in audit.values() if v["hard"]]
        tok = [len(r["prompt_ids"]) + len(r["completion_ids"]) for r in train]
        print(f"{a.prefix}_{x}: {len(train)} examples ({sum(tok) / 1e6:.2f}M tokens per epoch, longest {max(tok) / 1e3:.1f}k); "
              f"from hard subproblems {sum(v['train_ctx'] + v['train_sub'] for v in Hh)} "
              f"({sum(v['train_ctx'] for v in Hh)} written with the ladder in view, {sum(v['train_sub'] for v in Hh)} without); "
              f"hard subproblems with no example {sum(v['train_ctx'] + v['train_sub'] == 0 for v in Hh)} of {len(Hh)}; "
              f"probes {sum(q['half'] == 'A' for q in probe)} A + {sum(q['half'] == 'B' for q in probe)} B")
        print(f"   hard subproblems, samples right: no ladder {sum(v['sub_right'] for v in Hh)} of {sum(v['sub_samples'] for v in Hh)}; "
              f"easier ones in the prompt {sum(v.get('ctx_right', 0) for v in Hh)} of {sum(v.get('ctx_samples', 0) for v in Hh)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prompts", "files", "build"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per_hard", type=int, default=12, help="training samples per hard subproblem")
    ap.add_argument("--per_easy", type=int, default=2, help="training samples per other subproblem")
    ap.add_argument("--hold", type=int, default=3, help="easy subproblems kept out of training (probe half B)")
    ap.add_argument("--max_len", type=int, default=60000, help="longest prompt + completion, in tokens")
    ap.add_argument("--probe_len", type=int, default=20000, help="longest probe completion, in tokens")
    ap.add_argument("--n_probe", type=int, default=10, help="probe examples from trained subproblems")
    ap.add_argument("--no_ctx", action="store_true", help="leave the with-ladder samples out (dry run before they exist)")
    ap.add_argument("--prefix", default="sp2", help="names the output: runs/{prefix}_<x>/ and data/{prefix}_<x>.json")
    ap.add_argument("--only", default="", help="comma-separated ladders (e.g. hmmt_feb_2026_7); default: all seven")
    a = ap.parse_args()
    if a.only:
        # any ladder with a subproblem file, e.g. the 18 other-contest ones (cmimc_2025_38), not only the seven
        assert all((DATA / f"sub_{x}.json").exists() for x in a.only.split(",")), a.only
        NAMES[:] = a.only.split(",")
    {"prompts": prompts, "files": files, "build": build}[a.step](a)
