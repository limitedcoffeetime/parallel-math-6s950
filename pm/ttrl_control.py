"""No-vote control for the vote-as-teacher student (Claude's suggestion, Nov 16; not from the PI).

Round 1 trains on the samples that agree with the majority answer. About 95% of the finished samples agree with it
anyway, so the gain might come from training on finished samples at all, not from the vote. This builds the control:
the same problems as round 1 and the same number of examples per problem, drawn at random from that problem's
finished samples (at most --max_len tokens) whatever answer they give. The vote and the answer key pick nothing
(both are read for the audit lines only). The probe file is round 1's, and its held-out samples stay out of training.

Writes runs/{name}/train.jsonl, a copy of round 1's probe.jsonl, and data/{name}.json (audit).
Usage: PM_BACKEND=vllm uv run python -m pm.ttrl_control
"""

import argparse
import json
import random
import shutil

from pm.baseline import user_msg
from pm.budget_vote import groups
from pm.common import CTX, DATA, RUNS, Sampler, load_bench
from pm.split_half import BENCHES, MODEL


def main(a):
    s = Sampler(MODEL, tag="ttrl_round")
    stop = s.renderer.get_stop_sequences()[0]
    ref = json.load(open(DATA / f"{a.ref}.json"))
    want = {i: x["train_examples"] for i, x in ref["problems"].items() if x.get("train_examples")}
    old = {}
    for l in open(RUNS / a.ref / "train.jsonl"):
        x = json.loads(l)
        old.setdefault(x["id"], set()).add(x["sample"])
    held = {json.loads(l)["id"]: json.loads(l)["sample"] for l in open(RUNS / a.ref / "probe.jsonl")}
    train, audit = [], {}
    for b in BENCHES:
        base = {json.loads(l)["id"]: json.loads(l) for l in open(RUNS / f"{a.samples}_{b}.jsonl")}
        for r in load_bench(b):
            i = r["id"]
            if i not in want:
                continue
            smp = base[i]["samples"]
            toks, have = s.cached(user_msg(r["problem"]), CTX[MODEL] - 1268)
            assert len(have) >= len(smp) and all(h["n_tokens"] == x["n_tokens"] for h, x in zip(have, smp)), i
            cand = [k for k in range(len(smp)) if not smp[k]["truncated"] and len(toks) + smp[k]["n_tokens"] <= ref["max_len"]
                    and k != held.get(i)]
            assert all(have[k]["tokens"][-1] == stop for k in cand), i
            random.Random(f"{a.seed}/ctl/{i}").shuffle(cand)
            pick = cand[: want[i]]
            assert len(pick) == want[i], (i, len(pick), want[i])
            for k in pick:
                train.append({"id": i, "sample": k, "prompt_ids": toks, "completion_ids": have[k]["tokens"]})
            g = groups([(None if x["truncated"] else x["answer"], None) for x in smp])  # audit only
            lab = ref["problems"][i]["label"]
            win = next(g[k] for k in range(len(smp)) if not smp[k]["truncated"] and smp[k]["answer"] == lab)
            audit[i] = {"examples": len(pick), "finished_to_pick_from": len(cand), "agree_with_vote": sum(g[k] == win for k in pick),
                        "right": sum(bool(smp[k]["correct"]) for k in pick), "also_in_round_1": len(set(pick) & old[i]),
                        "unanimous": ref["problems"][i]["unanimous"]}
    out = RUNS / a.name
    out.mkdir(exist_ok=True)
    with open(out / "train.jsonl", "w") as f:
        for x in train:
            f.write(json.dumps(x) + "\n")
    shutil.copy(RUNS / a.ref / "probe.jsonl", out / "probe.jsonl")
    json.dump({"seed": a.seed, "ref": a.ref, "samples": a.samples, "problems": audit}, open(DATA / f"{a.name}.json", "w"), indent=1)
    tok = lambda x: len(x["prompt_ids"]) + len(x["completion_ids"])
    T, O = [tok(x) for x in train], [tok(json.loads(l)) for l in open(RUNS / a.ref / "train.jsonl")]
    n = len(train)
    tot = lambda k, f=lambda x: True: sum(x[k] for x in audit.values() if f(x))
    print(f"control: {n} examples from {len(audit)} problems, {sum(T) / 1e6:.2f}M tokens per epoch, mean {sum(T) / n / 1e3:.1f}k")
    print(f"round 1: {len(O)} examples, {sum(O) / 1e6:.2f}M tokens per epoch, mean {sum(O) / len(O) / 1e3:.1f}k")
    print(f"audit only: {tot('agree_with_vote')} of {n} agree with the vote ({tot('agree_with_vote') / n:.1%}), {tot('right')} are right "
          f"({tot('right') / n:.1%}), {tot('also_in_round_1')} are also in round 1's file")
    hard = lambda x: not x["unanimous"]
    print(f"  problems where the samples disagree: {tot('examples', hard)} examples, {tot('agree_with_vote', hard)} agree with the vote, "
          f"{tot('right', hard)} right")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ref", default="ttrl_r1", help="the round whose problems and per-problem counts are copied")
    ap.add_argument("--samples", default="baseline_q35")
    ap.add_argument("--name", default="ttrl_ctl")
    main(ap.parse_args())
