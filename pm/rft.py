"""Rejection-sampling fine-tuning (RFT) control for the team-distillation experiment.

Same problems and same student setup as pm.sdft: per problem, up to `per_problem` correct round-0
samples (the model's own solutions) are used as SFT targets; problems with none are skipped.
LoRA rank 32, lr 1e-4, batches of 32 problems, cosine schedule, per-token-mean loss.

Usage: uv run python -m pm.rft --name rft
"""

import argparse
import json
import math
import random
import time

import tinker
from tinker import types

from pm.common import BOX_INSTR, RUNS
from tinker_cookbook import checkpoint_utils, renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

MODEL = "Qwen/Qwen3-8B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="rft")
    ap.add_argument("--per_problem", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=1)
    a = ap.parse_args()
    tok = get_tokenizer(MODEL)
    rend = renderers.get_renderer("qwen3", tok)
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    rows = []
    for f in ["rsa_pilot.jsonl", "rsa_train.jsonl"]:
        rows += [json.loads(l) for l in open(RUNS / f)]
    random.Random(0).shuffle(rows)
    probs = []
    for r in rows:
        good = [s for s in r["round0"] if s["correct"] and not s["truncated"]][: a.per_problem]
        if not good:
            continue
        sp = rend.build_generation_prompt([{"role": "user", "content": r["problem"].strip() + "\n\n" + BOX_INSTR}]).to_ints()
        ex = []
        for s in good:
            comp = tok.encode(s["text"], add_special_tokens=False) + [end_id]
            ids = sp + comp
            ex.append((ids, [0.0] * len(sp) + [1.0] * len(comp)))
        probs.append(ex)
    steps_per_epoch = math.ceil(len(probs) / a.batch)
    total = steps_per_epoch * a.epochs
    print(f"{len(rows)} problems, {len(probs)} with a correct sample, "
          f"{sum(len(p) for p in probs)} examples, {total} steps", flush=True)

    log_dir = RUNS / a.name
    log_dir.mkdir(parents=True, exist_ok=True)
    tc = tinker.ServiceClient().create_lora_training_client(base_model=MODEL, rank=a.rank)
    mf = open(log_dir / "metrics.jsonl", "a")
    for step in range(total):
        ep, b = divmod(step, steps_per_epoch)
        exs = [e for p in probs[b * a.batch:(b + 1) * a.batch] for e in p]
        n_loss = sum(sum(w[1:]) for _, w in exs)
        batch = [types.Datum(model_input=types.ModelInput.from_ints(ids[:-1]),
                             loss_fn_inputs={"target_tokens": ids[1:], "weights": [x / n_loss for x in w[1:]]})
                 for ids, w in exs]
        warm = 3
        lr = a.lr * min(1.0, (step + 1) / warm) * (0.5 * (1 + math.cos(math.pi * step / total)) if step >= warm else 1.0)
        fb = tc.forward_backward(batch, loss_fn="cross_entropy")
        op = tc.optim_step(types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8))
        r = fb.result()
        op.result()
        nll = -sum(sum(lp * w for lp, w in zip(o["logprobs"].tolist(), d.loss_fn_inputs["weights"].tolist()))
                   for o, d in zip(r.loss_fn_outputs, batch))
        ntok = sum(len(ids) for ids, _ in exs)
        with open(RUNS / "ledger.jsonl", "a") as f:
            f.write(json.dumps({"t": time.time(), "tag": a.name, "model": MODEL, "train": ntok, "usd": ntok * 0.44 / 1e6}) + "\n")
        m = {"step": step + 1, "lr": lr, "nll": nll, "examples": len(exs), "tokens": ntok}
        mf.write(json.dumps(m) + "\n")
        mf.flush()
        print(m, flush=True)
    p = checkpoint_utils.save_checkpoint(tc, name=f"{a.name}-final", log_path=str(log_dir),
                                         loop_state={"batch": total}, kind="both")
    print("saved both", p, flush=True)


if __name__ == "__main__":
    main()
