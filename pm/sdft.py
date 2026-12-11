"""On-policy self-distillation (SDFT, Shenfeld et al. 2026) of a 'team' into one Qwen3-8B.

Student: Qwen3-8B (LoRA) sees only the problem and samples its own solution.
Teacher: frozen Qwen3-8B, same weights, but its prompt also holds privileged context:
  team    4 independent solution write-ups by the model (RSA round-0 candidates), may be wrong
  answer  only the correct final answer (control: is the team worth more than knowing the answer?)
The teacher re-scores every token of the student's solution (top-20 logprobs) and the student is
trained with cross-entropy toward the teacher's renormalized top-K distribution (forward KL over
top-K), as in tinker_cookbook.distillation.sdft. The teacher is told to solve from scratch without
mentioning its context, so its distribution does not push the student to cite missing solutions.

Usage: uv run python -m pm.sdft --teacher team --name sdft_team
"""

import argparse
import asyncio
import json
import math
import random
import time

import tinker
import torch
from tinker import types

from pm.common import BOX_INSTR, RUNS, grade, split_thinking
from pm.methods import writeup
from tinker_cookbook import checkpoint_utils, renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

MODEL = "Qwen/Qwen3-8B"
CTX = 32768
K_CANDS = 4
TOPK = 20
SKIP_FIRST = 3
P = {"prefill": 0.195, "sample": 0.60, "train": 0.44}

TEAM_T = """Here is a math problem, together with {k} solution attempts written independently by other solvers. Some or all of them may be wrong.

Problem:
{problem}

{cands}
Use these attempts only as private reference. Now write your own complete solution to the problem from scratch, reasoning carefully, and do not mention or refer to the attempts above.

{problem}

""" + BOX_INSTR.replace("{", "{{").replace("}", "}}")

ANSWER_T = """Here is a math problem. You have been told privately that its correct final answer is {answer}.
Use this only as private reference. Now write your own complete solution to the problem from scratch, reasoning carefully, and do not mention that you were told the answer.

{problem}

""" + BOX_INSTR.replace("{", "{{").replace("}", "}}")


def load_problems():
    rows = []
    for f in ["rsa_pilot.jsonl", "rsa_train.jsonl"]:
        p = RUNS / f
        if p.exists():
            rows += [json.loads(l) for l in open(p)]
    for r in rows:
        r.pop("round1", None)
        for s in r["round0"]:
            s.pop("text", None)  # keep memory small; finals are enough for the teacher
    return rows


def teacher_content(kind, r):
    if kind == "team":
        cands = r["round0"][:K_CANDS]
        return TEAM_T.format(k=K_CANDS, problem=r["problem"].strip(),
                             cands="\n".join(writeup(c, i + 1) for i, c in enumerate(cands)))
    return ANSWER_T.format(answer=r["answer"], problem=r["problem"].strip())


def ledger(tag, usd, **kw):
    with open(RUNS / "ledger.jsonl", "a") as f:
        f.write(json.dumps({"t": time.time(), "tag": tag, "model": MODEL, "usd": usd, **kw}) + "\n")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", choices=["team", "answer"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--group", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--max_tokens", type=int, default=24000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=0)
    a = ap.parse_args()

    log_dir = RUNS / a.name
    log_dir.mkdir(parents=True, exist_ok=True)
    tok = get_tokenizer(MODEL)
    rend = renderers.get_renderer("qwen3", tok)
    stop = rend.get_stop_sequences()
    probs = load_problems()
    random.Random(0).shuffle(probs)
    steps_per_epoch = len(probs) // a.batch
    total = steps_per_epoch * a.epochs
    print(f"{len(probs)} problems, {total} steps", flush=True)

    sc = tinker.ServiceClient()
    teacher = sc.create_sampling_client(base_model=MODEL)
    resume = checkpoint_utils.get_last_checkpoint(str(log_dir))
    if resume:
        tc = await sc.create_training_client_from_state_with_optimizer_async(resume.state_path)
        start = resume.batch
    else:
        tc = await sc.create_lora_training_client_async(base_model=MODEL, rank=a.rank)
        start = 0
    mf = open(log_dir / "metrics.jsonl", "a")

    for step in range(start, total):
        if a.max_steps and step - start >= a.max_steps:
            break
        t0 = time.time()
        ep, b = divmod(step, steps_per_epoch)
        batch = probs[b * a.batch:(b + 1) * a.batch]
        student = await tc.save_weights_and_get_sampling_client_async()

        async def rollout(r):
            sp = rend.build_generation_prompt([{"role": "user", "content": r["problem"].strip() + "\n\n" + BOX_INSTR}]).to_ints()
            tp = rend.build_generation_prompt([{"role": "user", "content": teacher_content(a.teacher, r)}]).to_ints()
            mt = min(a.max_tokens, CTX - len(tp) - 50)
            res = await student.sample_async(prompt=types.ModelInput.from_ints(sp), num_samples=a.group,
                                             sampling_params=types.SamplingParams(max_tokens=mt, stop=stop, temperature=0.6, top_p=0.95, top_k=20))
            outs = []
            for seq in res.sequences:
                comp = list(seq.tokens)
                text = tok.decode(comp, skip_special_tokens=False).replace("<|im_end|>", "")
                _, final = split_thinking(text)
                _, ok = grade(final or text, r["answer"])
                tf = await teacher.sample_async(prompt=types.ModelInput.from_ints(tp + comp), num_samples=1,
                                                sampling_params=types.SamplingParams(max_tokens=1),
                                                include_prompt_logprobs=True, topk_prompt_logprobs=TOPK)
                # compact: teacher top-K over completion positions only
                L = len(comp)
                ids = torch.zeros(L, TOPK, dtype=torch.long)
                lps = torch.full((L, TOPK), -1e9, dtype=torch.float32)
                have = torch.zeros(L, dtype=torch.bool)
                tk = tf.topk_prompt_logprobs or []
                for t in range(SKIP_FIRST, L):
                    j = len(tp) + t
                    e = tk[j] if j < len(tk) else None
                    if not e:
                        continue
                    e = e[:TOPK]
                    ids[t, : len(e)] = torch.tensor([i for i, _ in e])
                    lps[t, : len(e)] = torch.tensor([lp for _, lp in e])
                    have[t] = True
                del tf, tk
                outs.append({"sp": sp, "tp_len": len(tp), "comp": comp, "ok": ok, "ids": ids, "lps": lps, "have": have})
            return outs

        ro = [x for g in await asyncio.gather(*[rollout(r) for r in batch]) for x in g]

        # build (N, K) cross-entropy datums
        n_pos = sum(int(x["have"].sum()) for x in ro)
        datums, ent, tlp, ntlp = [], 0.0, 0.0, 0
        for x in ro:
            full = x["sp"] + x["comp"]
            N = len(full) - 1
            tgt = torch.zeros(N, TOPK, dtype=torch.long)
            w = torch.zeros(N, TOPK, dtype=torch.float32)
            h = x["have"]
            if h.any():
                lps = x["lps"][h]
                lps = lps - torch.logsumexp(lps, dim=1, keepdim=True)
                pr = lps.exp()
                pos = torch.nonzero(h).squeeze(1) + len(x["sp"]) - 1  # input position predicting comp[t]
                tgt[pos] = x["ids"][h]
                w[pos] = pr / max(1, n_pos)
                ent += -(pr * lps.clamp(min=-50)).sum().item()
                comp_t = torch.tensor(x["comp"])[h]
                match = (x["ids"][h] == comp_t.unsqueeze(1))
                hit = match.any(1)
                tlp += (lps * match).sum().item()
                ntlp += int(hit.sum())
            datums.append(types.Datum(model_input=types.ModelInput.from_ints(full[:-1]),
                                      loss_fn_inputs={"target_tokens": tinker.TensorData.from_torch(tgt),
                                                      "weights": tinker.TensorData.from_torch(w)}))
        warm = 3
        lr = a.lr * min(1.0, (step + 1) / warm) * (0.5 * (1 + math.cos(math.pi * step / total)) if step >= warm else 1.0)
        fb = await tc.forward_backward_async(datums, loss_fn="cross_entropy")
        op = await tc.optim_step_async(types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8))
        await fb.result_async()
        await op.result_async()

        samp = sum(len(x["comp"]) for x in ro)
        pre = sum(len(x["sp"]) for x in ro) + sum(x["tp_len"] + len(x["comp"]) for x in ro)
        trn = sum(len(x["sp"]) + len(x["comp"]) for x in ro)
        usd = samp * P["sample"] / 1e6 + pre * P["prefill"] / 1e6 + trn * P["train"] / 1e6
        ledger(a.name, usd, sample=samp, prefill=pre, train=trn)
        m = {"step": step + 1, "lr": lr, "student_acc": sum(x["ok"] for x in ro) / len(ro),
             "mean_len": samp / len(ro), "teacher_entropy": ent / max(1, n_pos),
             "teacher_logprob_of_student_tok": tlp / max(1, ntlp), "usd": round(usd, 2), "sec": round(time.time() - t0)}
        mf.write(json.dumps(m) + "\n")
        mf.flush()
        print(m, flush=True)
        if (step + 1) % 5 == 0 or step + 1 == total:
            kind = "both" if step + 1 == total else "state"
            p = await checkpoint_utils.save_checkpoint_async(tc, name=f"{a.name}-s{step+1:04d}", log_path=str(log_dir),
                                                 loop_state={"batch": step + 1}, kind=kind)
            print("saved", kind, p, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
