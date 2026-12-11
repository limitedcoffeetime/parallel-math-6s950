"""SFT Qwen3-8B (LoRA) on ThreadWeaver's public stage-1 trajectories, via Tinker.

Paper (stage-1 SFT): 959 GPT-5-rewritten trajectories, 8 epochs, batch 16, AdamW (0.9, 0.95),
lr 1e-5 full fine-tune, 5% warmup + cosine. Here: LoRA rank 32, lr 1e-4 (Tinker's LoRA/full-FT
ratio for Qwen3-8B is 10x), same schedule and batch size, per-token-mean loss per batch.

Usage: uv run python -m pm.tw_train --epochs 8 --name tw_sft
"""

import argparse
import json
import math
import random
import time

import tinker
from tinker import types

from pm.common import DATA, RUNS
from tinker_cookbook import checkpoint_utils

PRICE_TRAIN = 0.44


def to_datum(u, scale):
    ids, w = u["ids"], u["w"]
    return types.Datum(
        model_input=types.ModelInput.from_ints(ids[:-1]),
        loss_fn_inputs={"target_tokens": ids[1:], "weights": [x * scale for x in w[1:]]},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--save_epochs", default="2,4,8")
    ap.add_argument("--name", default="tw_sft")
    ap.add_argument("--max_steps", type=int, default=0)
    a = ap.parse_args()

    log_dir = RUNS / a.name
    log_dir.mkdir(parents=True, exist_ok=True)
    data = json.load(open(DATA / "threadweaver/units.json"))
    steps_per_epoch = len(data) // a.batch
    total = steps_per_epoch * a.epochs
    warm = max(1, int(0.05 * total))
    save_at = {int(e) * steps_per_epoch for e in a.save_epochs.split(",")}

    sc = tinker.ServiceClient()
    resume = checkpoint_utils.get_last_checkpoint(str(log_dir))
    if resume:
        tc = sc.create_training_client_from_state_with_optimizer(resume.state_path)
        start = resume.batch
        print("resuming at step", start, flush=True)
    else:
        tc = sc.create_lora_training_client(base_model="Qwen/Qwen3-8B", rank=a.rank)
        start = 0

    metrics_f = open(log_dir / "metrics.jsonl", "a")
    spent = 0.0
    for step in range(start, total):
        if a.max_steps and step - start >= a.max_steps:
            break
        epoch, b = divmod(step, steps_per_epoch)
        order = list(range(len(data)))
        random.Random(epoch).shuffle(order)
        traj = [data[i] for i in order[b * a.batch: (b + 1) * a.batch]]
        units = [u for t in traj for u in t["units"]]
        n_loss = sum(sum(u["w"][1:]) for u in units)
        batch = [to_datum(u, 1.0 / n_loss) for u in units]
        ntok = sum(len(u["ids"]) for u in units)

        if step < warm:
            lr = a.lr * (step + 1) / warm
        else:
            lr = a.lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
        t0 = time.time()
        fb = tc.forward_backward(batch, loss_fn="cross_entropy")
        op = tc.optim_step(types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.01))
        r = fb.result()
        op.result()
        # mean NLL over loss tokens (weights were pre-scaled to sum to 1)
        nll = -sum(
            sum(lp * w for lp, w in zip(o["logprobs"].tolist(), d.loss_fn_inputs["weights"].tolist()))
            for o, d in zip(r.loss_fn_outputs, batch)
        )
        spent += ntok * PRICE_TRAIN / 1e6
        m = {"step": step + 1, "epoch": epoch + 1, "lr": lr, "nll": nll, "units": len(units),
             "tokens": ntok, "sec": round(time.time() - t0, 1), "usd_run": round(spent, 2)}
        metrics_f.write(json.dumps(m) + "\n")
        metrics_f.flush()
        print(m, flush=True)
        with open(RUNS / "ledger.jsonl", "a") as f:
            f.write(json.dumps({"t": time.time(), "tag": a.name, "model": "Qwen/Qwen3-8B", "prefill": 0,
                                "sample": 0, "train": ntok, "usd": ntok * PRICE_TRAIN / 1e6}) + "\n")
        if (step + 1) in save_at or (step + 1) % 20 == 0:
            kind = "both" if (step + 1) in save_at else "state"
            p = checkpoint_utils.save_checkpoint(tc, name=f"{a.name}-s{step+1:04d}", log_path=str(log_dir),
                                                 loop_state={"batch": step + 1, "epoch": epoch + 1}, kind=kind)
            print("saved", kind, p, flush=True)


if __name__ == "__main__":
    main()
