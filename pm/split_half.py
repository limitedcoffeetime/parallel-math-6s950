"""Split-half fine-tuning test, step 1: build the training data. Runs on the Mac from the sample cache only;
nothing is sampled and the answer key is never used to pick what the model trains on.

The whole loop the PI asked for, at the smallest size that can show whether it works end to end:
  1. test-time compute gains accuracy  -> RSA (n=8, k=4, t=2) on the 93 problems, already run twice per problem;
  2. turn the gain into training data  -> the model's own ordinary samples that reach RSA's answer;
  3. distill into one model            -> LoRA on half the problems (A); test on A and on the untouched half (B).

Split: within each benchmark, problems are sorted by base accuracy and each neighbouring pair is split by a coin
flip, so the halves are equally hard (the key is used for this balancing only).
Label: RSA's answer, where its two runs agree. No agreement -> the problem gives no training data.
Examples: up to --per ordinary samples (of the 32 cached per problem) whose answer equals the label, not cut off,
at most --max_len tokens, picked at random with a fixed seed. Token ids are the exact prompt and completion ids,
so the student is trained on what it will be served.
--pick shortest takes the shortest such samples instead of random ones (the self-training recipe of "Self-Training
Elicits Concise Reasoning", arXiv 2502.20122; added by Claude, not from the PI). With the same seed the halves, the
labels and the problems are the same as with --pick random, so the random-pick student is its control arm.
Probes: short samples that match the label but were NOT picked for training, from A and from B, for the loss
checks in pm.train_lora (base vs LoRA vs LoRA merged in bf16).

Writes data/{name}.json (halves, labels, audit) and runs/{name}/{train,probe}.jsonl; --name defaults to split_half.
Usage: PM_BACKEND=vllm uv run python -m pm.split_half
       PM_BACKEND=vllm uv run python -m pm.split_half --pick shortest --name split_short
"""

import argparse
import json
import random

from pm.baseline import user_msg
from pm.common import CTX, DATA, RUNS, Sampler, load_bench, same

MODEL = "Qwen/Qwen3.5-9B"
BENCHES = ["aime_2026", "hmmt_feb_2026", "hmmt_nov_2025"]
RSA = "method_q35_rsa_n8_k4_t2"


def main(a):
    s = Sampler(MODEL, tag="split_half")
    rng = random.Random(a.seed)
    half, label, audit, train, probe = {}, {}, {}, [], []
    for b in BENCHES:
        rows = {r["id"]: r for r in load_bench(b)}
        base = {json.loads(l)["id"]: json.loads(l) for l in open(RUNS / f"baseline_q35_{b}.jsonl")}
        rsa = {json.loads(l)["id"]: json.loads(l) for l in open(RUNS / f"{RSA}_{b}.jsonl")}
        acc = {i: sum(x["correct"] for x in base[i]["samples"]) / len(base[i]["samples"]) for i in rows}
        order = sorted(rows, key=lambda i: (acc[i], i))
        for j in range(0, len(order), 2):
            pair = order[j: j + 2]
            rng.shuffle(pair)
            for i, h in zip(pair, "AB" if len(pair) == 2 else rng.choice(["A", "B"])):
                half[i] = h
        for i, r in rows.items():
            r0, r1 = rsa[i]["runs"][:2]
            label[i] = r0["answer"] if same(r0["answer"], r1["answer"]) else None
            toks, have = s.cached(user_msg(r["problem"]), CTX[MODEL] - 1268)
            smp = base[i]["samples"]
            assert len(have) >= len(smp) and all(h["n_tokens"] == x["n_tokens"] for h, x in zip(have, smp)), i
            match = [k for k, x in enumerate(smp) if label[i] is not None and same(x["answer"], label[i])
                     and not x["truncated"] and len(toks) + x["n_tokens"] <= a.max_len]
            assert all(have[k]["tokens"][-1] == s.renderer.get_stop_sequences()[0] for k in match), i
            pr = random.Random(f"{a.seed}/{i}")
            pr.shuffle(match)
            if a.pick == "shortest":  # stable sort: ties stay in the shuffled order
                match.sort(key=lambda k: smp[k]["n_tokens"])
            picked, rest = (match[: a.per], match[a.per:]) if half[i] == "A" else ([], match)
            for k in picked:
                train.append({"id": i, "sample": k, "prompt_ids": toks, "completion_ids": have[k]["tokens"]})
            short = [k for k in rest if smp[k]["n_tokens"] <= a.probe_len]
            if short:
                k = short[0]
                probe.append({"id": i, "sample": k, "half": half[i], "prompt_ids": toks,
                              "completion_ids": have[k]["tokens"]})
            audit[i] = {"bench": b, "half": half[i], "base_acc": acc[i], "label": label[i],
                        "label_correct": bool(r0["correct"]) if label[i] is not None else None,
                        "rsa_acc": sum(bool(x["correct"]) for x in (r0, r1)) / 2,
                        "matching_samples": len(match), "train_examples": len(picked)}
    pr = random.Random(a.seed)
    probe = sorted(probe, key=lambda x: x["id"])
    pr.shuffle(probe)
    probe = [x for h in "AB" for x in [p for p in probe if p["half"] == h][: a.n_probe]]
    out = RUNS / a.name
    out.mkdir(exist_ok=True)
    for name, R in (("train", train), ("probe", probe)):
        with open(out / f"{name}.jsonl", "w") as f:
            for x in R:
                f.write(json.dumps(x) + "\n")
    json.dump({"seed": a.seed, "per": a.per, "max_len": a.max_len, **({"pick": a.pick} if a.pick != "random" else {}),
               "problems": audit}, open(DATA / f"{a.name}.json", "w"), indent=1)

    for h in "AB":
        P = [x for x in audit.values() if x["half"] == h]
        L = [x for x in P if x["label"] is not None]
        print(f"half {h}: {len(P)} problems ({', '.join(str(sum(x['bench'] == b for x in P)) for b in BENCHES)} per "
              f"benchmark); base accuracy {sum(x['base_acc'] for x in P) / len(P):.3f}, RSA {sum(x['rsa_acc'] for x in P) / len(P):.3f}; "
              f"RSA runs agree on {len(L)} (label right on {sum(x['label_correct'] for x in L)}, audit only); "
              f"no sample reaches the label on {sum(x['matching_samples'] == 0 for x in L)}")
    T = [len(x["prompt_ids"]) + len(x["completion_ids"]) for x in train]
    ids = {x["id"] for x in train}
    wrong = sum(not audit[x["id"]]["label_correct"] for x in train)
    print(f"train: {len(train)} examples from {len(ids)} problems, {sum(T) / 1e6:.2f}M tokens, mean {sum(T) / len(T) / 1e3:.1f}k, "
          f"longest {max(T) / 1e3:.1f}k; examples with a wrong label (audit only): {wrong}")
    print(f"probe: {sum(p['half'] == 'A' for p in probe)} from A, {sum(p['half'] == 'B' for p in probe)} from B, "
          f"mean {sum(len(p['completion_ids']) for p in probe) / len(probe) / 1e3:.1f}k tokens")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per", type=int, default=4, help="training samples per problem")
    ap.add_argument("--max_len", type=int, default=60000, help="longest prompt + completion, in tokens")
    ap.add_argument("--probe_len", type=int, default=20000, help="longest probe completion, in tokens")
    ap.add_argument("--n_probe", type=int, default=10, help="probe examples per half")
    ap.add_argument("--pick", choices=["random", "shortest"], default="random", help="which matching samples to train on")
    ap.add_argument("--name", default="split_half", help="names the output files")
    main(ap.parse_args())
