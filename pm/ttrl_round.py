"""Vote-as-teacher loop: build one round's training data. Runs on the Mac from the sample cache only; nothing is
sampled, and the answer key is never used to pick what the model trains on (it is read for the audit lines only).

The method is TTRL ("Test-Time Reinforcement Learning", arXiv 2504.16084; found by Claude, not from the PI): sample
many answers to an unlabelled question, take the majority answer as if it were the key, and reinforce the samples
that agree with it. TTRL does this with RL and fresh samples at every step. This is the same idea in rounds on one
GPU: a round fine-tunes on the samples that agree with the vote, the student is tested with fresh samples, and
those samples can feed the next round.

Round 1 reads the unchanged model's 32 samples per problem (the defaults). A later round reads the last student's
own samples instead: --samples names its result files (runs/{samples}_{bench}.jsonl) and --adapter the name it was
sampled under (the sample cache is keyed by it); the student is then trained further with pm.train_lora --init.

Label: the answer most of a problem's 32 ordinary samples give (cut-off samples do not vote). A problem gives no
training data if fewer than --min_votes samples give that answer or another answer ties with it.
Split: the halves of the split-half pilot (data/split_half.json), so the pilot's student and half B stay
comparable. Only half A is trained on; half B is never seen.
Examples: the samples that give the label, finished, at most --max_len tokens.
  - problems where the samples disagree: up to --per_hard of them (0 = all). These carry the signal.
  - problems where all the samples give the label: --per_easy of them. Reinforcing every sample equally teaches
    nothing new (in RL terms the advantage is zero); a few are kept so the easy problems stay in the mix.
Probes: one short agreeing sample per probe problem, held out of training, from A and from B, for the loss checks
in pm.train_lora.

Bigger pool (Claude's suggestion, Nov 13): the same recipe on problems from other competitions, so that every one
of the 93 test problems is unseen by the student. --benches names the problem sets and --halves none drops the
A/B split of the test set: every problem is trained on ("A") except --hold of them picked by the seed ("B"), which
only give probe examples, as unseen problems for the loss check. The samples are the unchanged model's from our own
GPUs (pm.budget_eval --label base_vllm --benches ... --n 16), so --samples budget_base_vllm --adapter base_vllm.

Writes data/{name}.json (labels, audit) and runs/{name}/{train,probe}.jsonl.
Usage: PM_BACKEND=vllm uv run python -m pm.ttrl_round
       PM_BACKEND=vllm uv run python -m pm.ttrl_round --name ttrl_r2 --samples budget_ttrl_r1_lr3 --adapter ttrl_r1_lr3
       PM_BACKEND=vllm uv run python -m pm.ttrl_round --name ttrl_pool --samples budget_base_vllm --adapter base_vllm \
           --halves none --benches aime_2024,aime_2025,hmmt_feb_2025,brumo_2025,smt_2025,cmimc_2025
"""

import argparse
import json
import random

from pm.baseline import user_msg
from pm.budget_vote import groups
from pm.common import CTX, DATA, RUNS, Sampler, load_bench
from pm.split_half import BENCHES, MODEL


def main(a):
    s = Sampler(MODEL, tag="ttrl_round", model_path=a.adapter or None)
    stop = s.renderer.get_stop_sequences()[0]
    benches = a.benches.split(",")
    if a.halves == "none":
        ids = sorted(r["id"] for b in benches for r in load_bench(b))
        assert not {i.split("/")[0] for i in ids} & set(BENCHES), "a pool without a split must not hold test problems"
        random.Random(f"{a.seed}/hold").shuffle(ids)
        half = {i: "B" if k < a.hold else "A" for k, i in enumerate(ids)}
    else:
        half = {i: x["half"] for i, x in json.load(open(DATA / f"{a.halves}.json"))["problems"].items()}
    P = {}
    for b in benches:
        base = {json.loads(l)["id"]: json.loads(l) for l in open(RUNS / f"{a.samples}_{b}.jsonl")}
        for r in load_bench(b):
            i = r["id"]
            smp = base[i]["samples"]
            toks, have = s.cached(user_msg(r["problem"]), CTX[MODEL] - 1268)
            assert len(have) >= len(smp) and all(h["n_tokens"] == x["n_tokens"] for h, x in zip(have, smp)), i
            g = groups([(None if x["truncated"] else x["answer"], None) for x in smp])
            n = {}
            for j in g:
                if j is not None:
                    n[j] = n.get(j, 0) + 1
            top = sorted(n, key=lambda j: -n[j])
            first, second = (n[top[0]] if top else 0), (n[top[1]] if len(top) > 1 else 0)
            win = top[0] if first >= a.min_votes and first > second else None
            agree = [k for k in range(len(smp)) if win is not None and g[k] == win]
            match = [k for k in agree if len(toks) + smp[k]["n_tokens"] <= a.max_len]
            assert all(have[k]["tokens"][-1] == stop for k in match), i
            random.Random(f"{a.seed}/{i}").shuffle(match)
            P[i] = {"bench": b, "half": half[i], "toks": toks, "have": have, "match": match,
                    "short": next((k for k in match if smp[k]["n_tokens"] <= a.probe_len), None),
                    "audit": {"bench": b, "half": half[i], "samples": len(smp), "answered": sum(n.values()),
                              "votes": first, "runner_up": second, "label": smp[agree[0]]["answer"] if agree else None,
                              "label_correct": bool(smp[agree[0]]["correct"]) if agree else None,  # audit only
                              "base_acc": sum(bool(x["correct"]) for x in smp) / len(smp),
                              "unanimous": first == len(smp), "matching_samples": len(match)}}

    # probe problems first, so their held-out sample never reaches the training file
    probe = []
    for h in "AB":
        cand = sorted(i for i, p in P.items() if p["half"] == h and p["short"] is not None and len(p["match"]) > 1)
        random.Random(f"{a.seed}/probe/{h}").shuffle(cand)
        for i in cand[: a.n_probe]:
            p = P[i]
            probe.append({"id": i, "sample": p["short"], "half": h, "prompt_ids": p["toks"],
                          "completion_ids": p["have"][p["short"]]["tokens"]})
    held = {x["id"]: x["sample"] for x in probe}
    train = []
    for i, p in P.items():
        cand = [k for k in p["match"] if k != held.get(i)] if p["half"] == "A" else []
        cap = a.per_easy if p["audit"]["unanimous"] else (a.per_hard or len(cand))
        for k in cand[:cap]:
            train.append({"id": i, "sample": k, "prompt_ids": p["toks"], "completion_ids": p["have"][k]["tokens"]})
        p["audit"]["train_examples"] = len(cand[:cap])

    out = RUNS / a.name
    out.mkdir(exist_ok=True)
    for name, R in (("train", train), ("probe", probe)):
        with open(out / f"{name}.jsonl", "w") as f:
            for x in R:
                f.write(json.dumps(x) + "\n")
    audit = {i: p["audit"] for i, p in P.items()}
    json.dump({"seed": a.seed, "samples": a.samples, "adapter": a.adapter, "halves": a.halves, "benches": benches, "hold": a.hold,
               "min_votes": a.min_votes, "per_hard": a.per_hard,
               "per_easy": a.per_easy, "max_len": a.max_len, "problems": audit}, open(DATA / f"{a.name}.json", "w"), indent=1)

    for h in "AB":
        Q = [x for x in audit.values() if x["half"] == h]
        L = [x for x in Q if x["label"] is not None]
        print(f"half {h}: {len(Q)} problems; one sample right {sum(x['base_acc'] for x in Q) / len(Q):.1%}; the vote gives a label "
              f"on {len(L)} (right on {sum(x['label_correct'] for x in L)}, audit only; so the vote scores "
              f"{sum(x['label_correct'] for x in L) / len(Q):.1%}); all samples agree on {sum(x['unanimous'] for x in Q)}")
    tok = lambda x: len(x["prompt_ids"]) + len(x["completion_ids"])
    for name, f in (("all samples agree", lambda x: x["unanimous"]),
                    ("most agree (at least 3 in 4)", lambda x: not x["unanimous"] and x["votes"] >= 0.75 * x["samples"]),
                    ("fewer agree", lambda x: x["votes"] < 0.75 * x["samples"])):
        T = [x for x in train if f(audit[x["id"]])]
        if T:
            print(f"  {name:30s} {len({x['id'] for x in T}):2d} problems, {len(T):3d} examples, {sum(map(tok, T)) / 1e6:5.2f}M tokens; "
                  f"examples with a wrong label (audit only): {sum(not audit[x['id']]['label_correct'] for x in T)}")
    T = [tok(x) for x in train]
    print(f"train: {len(train)} examples from {len({x['id'] for x in train})} problems, {sum(T) / 1e6:.2f}M tokens per epoch, "
          f"mean {sum(T) / len(T) / 1e3:.1f}k, longest {max(T) / 1e3:.1f}k")
    print(f"probe: {sum(p['half'] == 'A' for p in probe)} from A, {sum(p['half'] == 'B' for p in probe)} from B, "
          f"mean {sum(len(p['completion_ids']) for p in probe) / len(probe) / 1e3:.1f}k tokens")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", default="baseline_q35", help="runs/{samples}_{bench}.jsonl hold the 32 samples per problem")
    ap.add_argument("--adapter", default="", help="name the samples were drawn under (a student); empty = the unchanged model")
    ap.add_argument("--halves", default="split_half", help="data/{halves}.json holds the A/B split; 'none' = no split: "
                    "train on every problem of --benches except --hold of them")
    ap.add_argument("--benches", default=",".join(BENCHES), help="problem sets to build from")
    ap.add_argument("--hold", type=int, default=12, help="with --halves none: problems kept out of training, for the loss check")
    ap.add_argument("--min_votes", type=int, default=3, help="fewest samples that must give the winning answer")
    ap.add_argument("--per_hard", type=int, default=12, help="training samples per problem where the samples disagree (0 = all)")
    ap.add_argument("--per_easy", type=int, default=4, help="training samples per problem where all the samples agree")
    ap.add_argument("--max_len", type=int, default=60000, help="longest prompt + completion, in tokens")
    ap.add_argument("--probe_len", type=int, default=20000, help="longest probe completion, in tokens")
    ap.add_argument("--n_probe", type=int, default=10, help="probe examples per half")
    ap.add_argument("--name", default="ttrl_r1", help="names the output files")
    main(ap.parse_args())
