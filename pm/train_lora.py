"""LoRA-fine-tune Qwen3.5-9B on examples built by pm.short_data (thinking-budget distillation, step 2) or
pm.split_half (split-half test, step 2): any {prompt_ids, completion_ids} jsonl.

Recipe (measured to fit one GPU in pm.train_check: 64k tokens -> 64 GB, 9 s/step on a B200): LoRA rank 32 on every
Linear layer except the output head, bf16 base weights with fp32 adapter weights, gradient checkpointing, the loss
computed in 4k-token chunks. Loss is the mean over the completion tokens of each example (the prompt is not
trained on); one example per forward pass, --accum of them per optimizer step; Adam (0.9, 0.95), lr 1e-4 with
warmup then cosine decay, gradient norm clipped at 1.

Made for a preemptible partition: every --ckpt_every optimizer steps the adapter, optimizer state and position are
written to runs/adapters/{name}/ckpt.pt, and a restarted job continues from there with the same example order.

Probe losses (examples the training never sees, from both halves) are measured before training, after each epoch,
and once more after the adapter has been merged into the bf16 weights the way a served model would carry it. The
base weights sit exactly on the bf16 grid and a short run's update is only a few grid steps, so rounding can eat
part of it: "kept" is the share of the adapter's loss change on half-A probes that survives the merge, and it
decides how the student is served ("serve_dtype": bf16 if kept is within 0.9-1.1, else fp32).

--init NAME continues a finished student (a later round of pm.ttrl_round): the adapter starts from
runs/adapters/NAME instead of a zero update, with a fresh optimizer and schedule. The saved adapter is then the
whole update (the earlier rounds plus this one), so pm.merge_lora serves it like any other. The job stops before
training if the saved tensors do not match this model's adapter one for one, or if loading them leaves the probe
loss where the unchanged model had it. In such a run the "base" probe loss is the starting student's (the unchanged
model's is kept under "init"), and "kept" is the share of this round's loss change that survives the merge.

Writes runs/adapters/{name}/ (PEFT adapter + fingerprints of the base weights for pm.merge_lora) and
runs/train_{name}.json.
Usage (GPU job, train env): python -m pm.train_lora --name split_a --model_dir /path/Qwen3.5-9B
"""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parent.parent


def completion_loss(hidden, lm_head, labels, chunk=4096):
    """Mean cross-entropy over the positions whose label is not -100, without ever holding the full logits."""
    total, count = hidden.new_zeros((), dtype=torch.float32), 0
    for i in range(0, hidden.shape[1] - 1, chunk):
        y = labels[:, i + 1: i + 1 + chunk]
        n = int((y != -100).sum())
        if n == 0:
            continue
        h = hidden[:, i: i + y.shape[1]]

        def f(h, y):
            return F.cross_entropy(lm_head(h).float().flatten(0, 1), y.flatten(), ignore_index=-100, reduction="sum")

        total = total + (checkpoint(f, h, y, use_reentrant=False) if torch.is_grad_enabled() else f(h, y))
        count += n
    return total / max(count, 1), count


def tensors(ex, dev):
    ids = torch.tensor([ex["prompt_ids"] + ex["completion_ids"]], device=dev)
    labels = ids.clone()
    labels[:, : len(ex["prompt_ids"])] = -100
    return ids, labels


@torch.no_grad()
def probe_loss(model, probe, dev):
    """Mean per-example loss on the probe examples, by half."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    was = base.training
    base.eval()
    out = {}
    for ex in probe:
        ids, labels = tensors(ex, dev)
        loss, _ = completion_loss(base.model(input_ids=ids).last_hidden_state, base.get_output_embeddings(), labels)
        out.setdefault(ex["half"], []).append(float(loss))
    base.train(was)
    return {h: sum(v) / len(v) for h, v in sorted(out.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--name", default="split_a")
    ap.add_argument("--data", default="runs/split_half/train.jsonl")
    ap.add_argument("--probe", default="runs/split_half/probe.jsonl")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--init", default="", help="start from the finished adapter runs/adapters/{init} (same rank), not from zero")
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--ckpt_every", type=int, default=10, help="optimizer steps between checkpoints")
    ap.add_argument("--limit", type=int, default=0, help="only the first N examples (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    dev = a.device
    cuda = dev.startswith("cuda")
    data = [json.loads(l) for l in open(ROOT / a.data)]
    if a.limit:
        data = data[: a.limit]
    probe = [json.loads(l) for l in open(ROOT / a.probe)] if a.probe else []
    order = []
    for e in range(a.epochs):
        p = list(range(len(data)))
        random.Random(a.seed * 1000 + e).shuffle(p)
        order += p
    n_opt = math.ceil(len(order) / a.accum)
    warm = max(1, round(a.warmup * n_opt))
    print(f"{len(data)} examples, {sum(len(x['prompt_ids']) + len(x['completion_ids']) for x in data) / 1e6:.2f}M tokens "
          f"per epoch, {a.epochs} epochs, {n_opt} optimizer steps ({warm} warmup), {len(probe)} probe examples", flush=True)

    torch.manual_seed(a.seed)
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=torch.bfloat16, device_map={"": dev})
    names = {n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    targets = sorted(names - {"lm_head"})
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.rank, target_modules=targets, lora_dropout=0.0))
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()  # HF only checkpoints layers in training mode
    base = model.get_base_model()
    lm_head, body = base.get_output_embeddings(), base.model
    lora = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert lora and all("lora_" in n for n in lora), "only adapter weights should train"
    print("LoRA targets:", targets, "| adapter dtype", next(iter(lora.values())).dtype, flush=True)
    opt = torch.optim.AdamW(lora.values(), lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)

    out = ROOT / "runs" / "adapters" / a.name
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "ckpt.pt"
    # First values of every adapted base weight, so pm.merge_lora can prove it adds each update to the right tensor.
    fp = {n[: -len(".base_layer")]: [float(v) for v in m.weight.detach().flatten()[:8].float().cpu()]
          for n, m in base.named_modules() if n.endswith(".base_layer")}
    json.dump(fp, open(out / "fingerprint.json", "w"))
    pos, log = 0, {"args": vars(a), "gpu": torch.cuda.get_device_name(0) if cuda else "cpu", "targets": targets,
                   "n_examples": len(data), "steps": [], "probe": {}, "skipped": [], "restarts": 0, "seconds": 0.0}
    if ckpt.exists():
        st = torch.load(ckpt, map_location="cpu")
        assert st["n_order"] == len(order), "checkpoint is from a different run; delete it or use another --name"
        with torch.no_grad():
            for n, p in lora.items():
                p.copy_(st["lora"][n])
        opt.load_state_dict(st["opt"])
        pos, log = st["pos"], st["log"]
        log["restarts"] += 1
        print(f"== resumed at example {pos} of {len(order)} (restart {log['restarts']})", flush=True)
    elif a.init:
        from safetensors.torch import load_file
        assert a.init != a.name, "--init must name another, finished adapter"
        src = ROOT / "runs" / "adapters" / a.init / "adapter_model.safetensors"
        w = load_file(src)
        key = {n: n.replace(".lora_A.default.", ".lora_A.").replace(".lora_B.default.", ".lora_B.") for n in lora}
        odd = set(key.values()) ^ set(w)
        assert not odd, f"{src} does not match this model's adapter: {len(odd)} names differ, e.g. {sorted(odd)[:2]}"
        unchanged = probe_loss(model, probe, dev)  # the update is still zero here
        print("probe loss, unchanged model:", unchanged, flush=True)
        with torch.no_grad():
            for n, p in lora.items():
                assert p.shape == w[key[n]].shape, f"{n}: {tuple(p.shape)} here, {tuple(w[key[n]].shape)} in {a.init}"
                p.copy_(w[key[n]])
        nz = [bool(p.detach().abs().max() > 0) for n, p in lora.items() if ".lora_B." in n]
        assert any(nz), f"{src}: every lora_B is zero, so this adapter was never trained"
        log["probe"]["base"] = probe_loss(model, probe, dev)
        log["init"] = {"adapter": a.init, "tensors": len(w), "lora_B_nonzero": sum(nz), "lora_B": len(nz), "probe_unchanged": unchanged}
        print(f"== started from adapter {a.init}: {len(w)} tensors loaded, {sum(nz)} of {len(nz)} lora_B are non-zero", flush=True)
        print(f"probe loss, start ({a.init}):", log["probe"]["base"], flush=True)
        assert not probe or log["probe"]["base"] != unchanged, "loading the adapter did not change the probe loss"
    else:
        log["probe"]["base"] = probe_loss(model, probe, dev)
        print("probe loss, base model:", log["probe"]["base"], flush=True)

    def save_ckpt():
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"lora": {n: p.detach().cpu() for n, p in lora.items()}, "opt": opt.state_dict(), "pos": pos,
                    "n_order": len(order), "log": log}, tmp)
        os.replace(tmp, ckpt)

    t0, run_loss, run_tok = time.time(), [], 0
    opt.zero_grad(set_to_none=True)
    while pos < len(order):
        ex = data[order[pos]]
        try:
            ids, labels = tensors(ex, dev)
            loss, n = completion_loss(body(input_ids=ids).last_hidden_state, lm_head, labels)
            (loss / a.accum).backward()
            run_loss.append(float(loss.detach()))
            run_tok += ids.shape[1]
            if not math.isfinite(run_loss[-1]):
                raise SystemExit(f"loss is {run_loss[-1]} at example {pos} ({ex['id']}): stopping")
        except torch.OutOfMemoryError:
            log["skipped"].append({"pos": pos, "id": ex["id"], "tokens": len(ex["prompt_ids"]) + len(ex["completion_ids"])})
            print(f"OUT OF MEMORY on {ex['id']} ({log['skipped'][-1]['tokens']} tokens): skipped", flush=True)
            ids = labels = loss = None
            torch.cuda.empty_cache()
        pos += 1
        if pos % a.accum == 0 or pos == len(order):
            k = (pos - 1) // a.accum  # optimizer step index
            lr = a.lr * ((k + 1) / warm if k < warm else 0.5 * (1 + math.cos(math.pi * (k - warm) / max(1, n_opt - warm))))
            for g in opt.param_groups:
                g["lr"] = lr
            gn = float(torch.nn.utils.clip_grad_norm_(lora.values(), 1.0))
            opt.step()
            opt.zero_grad(set_to_none=True)
            dt = time.time() - t0
            log["seconds"] += dt
            log["steps"].append({"step": k + 1, "epoch": pos / len(data), "loss": sum(run_loss) / max(1, len(run_loss)),
                                 "lr": lr, "grad_norm": gn, "tokens": run_tok, "sec": dt})
            print(f"step {k + 1:4d}/{n_opt} epoch {pos / len(data):.2f} loss {log['steps'][-1]['loss']:.4f} lr {lr:.2e} "
                  f"grad {gn:.2f} {run_tok / max(dt, 1e-9) / 1e3:.1f}k tok/s"
                  + (f" peak {torch.cuda.max_memory_allocated() / 2**30:.0f} GB" if cuda else ""), flush=True)
            t0, run_loss, run_tok = time.time(), [], 0
            if (k + 1) % a.ckpt_every == 0 and pos < len(order):
                save_ckpt()
                t0 = time.time()
        if pos % len(data) == 0 and pos < len(order) and probe:  # end of an epoch (the last one is probed below)
            t1 = time.time()
            e = pos // len(data)
            log["probe"][f"epoch{e}"] = probe_loss(model, probe, dev)
            print(f"probe loss after epoch {e}:", log["probe"][f"epoch{e}"], flush=True)
            t0 += time.time() - t1

    model.save_pretrained(out)
    if probe:
        log["probe"]["lora"] = probe_loss(model, probe, dev)
        merged = model.merge_and_unload()  # adds each update into the bf16 weight, rounding to the bf16 grid
        log["probe"]["merged_bf16"] = probe_loss(merged, probe, dev)
        b, l, m = (log["probe"][x] for x in ("base", "lora", "merged_bf16"))
        h = "A" if "A" in b else sorted(b)[0]
        change = b[h] - l[h]
        log["kept"] = (b[h] - m[h]) / change if abs(change) > 1e-6 else None
        log["serve_dtype"] = "bf16" if log["kept"] is not None and 0.9 <= log["kept"] <= 1.1 else "fp32"
        print(f"probe loss  base {b}\n            lora {l}\n     merged bf16 {m}", flush=True)
        print(f"== share of the adapter's loss change on half {h} that survives a bf16 merge: "
              f"{log['kept'] if log['kept'] is None else round(log['kept'], 3)} -> serve as {log['serve_dtype']}", flush=True)
    else:
        log["serve_dtype"] = "fp32"
    json.dump(log, open(ROOT / "runs" / f"train_{a.name}.json", "w"), indent=1)
    ckpt.unlink(missing_ok=True)
    print(f"== done: {len(log['steps'])} optimizer steps in {log['seconds'] / 60:.1f} min, {len(log['skipped'])} examples "
          f"skipped, {log['restarts']} restarts; adapter in {out}", flush=True)


if __name__ == "__main__":
    main()
