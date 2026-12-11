"""Can we LoRA-fine-tune Qwen3.5-9B on 64k-token traces on one GPU? (feasibility check, no real training)

Takes one real cached 64k-context trace, cuts it to each test length, and runs forward + backward with LoRA
rank 32 (as in steps 2a/2b), gradient checkpointing, bf16, and a chunked loss (full 64k x 248k-vocab logits
alone would be 32 GB). Reports peak GPU memory and seconds per step at each length.

Usage (GPU job, train env): python -m pm.train_check --model_dir /path/Qwen3.5-9B --lens 8192,16384,32768,65536
"""

import argparse
import json
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def chunked_loss(hidden, lm_head, labels, chunk=4096):
    total, count = hidden.new_zeros((), dtype=torch.float32), 0
    for i in range(0, hidden.shape[1] - 1, chunk):
        h = hidden[:, i : i + chunk]
        y = labels[:, i + 1 : i + 1 + chunk]
        h = h[:, : y.shape[1]]

        def f(h, y):
            return F.cross_entropy(lm_head(h).float().flatten(0, 1), y.flatten(), reduction="sum")

        total = total + checkpoint(f, h, y, use_reentrant=False)
        count += y.numel()
    return total / count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--lens", default="8192,16384,32768,65536")
    ap.add_argument("--trace", required=True, help="cache .jsonl with long sampled traces")
    ap.add_argument("--out", default="runs/train_check.json")
    a = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model_dir)
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=torch.bfloat16, device_map={"": 0})
    print(type(model).__name__, flush=True)
    names = {n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    targets = sorted(names - {"lm_head"})
    print("LoRA targets:", targets, flush=True)
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=32, target_modules=targets, lora_dropout=0.0))
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()  # HF only checkpoints layers in training mode; from_pretrained returns eval mode
    base = model.get_base_model()
    lm_head = base.get_output_embeddings()
    body = base.model  # decoder stack, returns hidden states without the vocab projection

    longest = max((json.loads(l) for l in open(a.trace)), key=lambda c: c["n_tokens"])["tokens"]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    res = []
    for L in [int(x) for x in a.lens.split(",")]:
        ids = torch.tensor([(longest * (L // len(longest) + 1))[:L]], device="cuda")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            times = []
            for step in range(2):
                torch.cuda.synchronize()
                t = time.time()
                hidden = body(input_ids=ids).last_hidden_state
                loss = chunked_loss(hidden, lm_head, ids)
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                times.append(time.time() - t)
            r = {"len": L, "ok": True, "loss": float(loss.detach()), "sec_per_step": times[-1],
                 "peak_gb": torch.cuda.max_memory_allocated() / 2**30}
        except torch.cuda.OutOfMemoryError as e:
            r = {"len": L, "ok": False, "error": "OOM", "peak_gb": torch.cuda.max_memory_allocated() / 2**30}
            opt.zero_grad(set_to_none=True)
        print(json.dumps(r), flush=True)
        res.append(r)
    json.dump({"gpu": torch.cuda.get_device_name(0), "results": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
