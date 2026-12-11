"""Write a copy of the base weights with a LoRA adapter (pm.train_lora) added in, so vLLM serves the student as an
ordinary model (run by slurm/pm_job.sh on the job's own node-local disk).

Each update (B @ A) * alpha / r is computed in fp32 and added to the matching base tensor, then stored as
  --dtype bf16: rounded back to the bf16 grid (same size and speed as the base model; pm.train_lora measures how
                much of the update survives the rounding and picks the dtype), or
  --dtype fp32: exact; the server must then run with --dtype float32.
The adapter was trained on the text-only view of the checkpoint, so its module paths can differ from the
checkpoint's tensor names by a prefix. A tensor is matched by the longest common name ending and its shape, must be
the only match, and must start with the same values the trainer recorded (fingerprint.json): a wrong match stops
the job before anything is served.

Usage: python -m pm.merge_lora --base /path/Qwen3.5-9B --adapter runs/adapters/split_a --out /tmp/x --dtype bf16
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def find(path, shape, keys, same):
    """The checkpoint tensor for adapter module `path`: longest matching name ending, right shape, unique.

    The checkpoint can repeat an ending in another part of the model (Qwen3.5-9B has `mtp.layers.0.mlp.down_proj`
    beside `model.language_model.layers.0.mlp.down_proj`, same shape). Then the tensor under the module's own
    top-level name is taken, and if that still leaves several, the one that starts with the values the trainer
    recorded (`same(k)`).
    """
    parts = path.split(".")
    for j in range(len(parts) - 1):
        end = ".".join(parts[j:]) + ".weight"
        c = [k for k in keys if (k == end or k.endswith("." + end)) and tuple(keys[k]) == shape]
        if len(c) > 1:
            c = [k for k in c if k.split(".")[0] == parts[0]] or c
        if len(c) > 1:
            c = [k for k in c if same(k)]
            assert c, f"{path}: none of the tensors that match by name starts with the trained values"
        if c:
            assert len(c) == 1, f"{path}: {len(c)} checkpoint tensors match ({c[:3]})"
            return c[0]
    raise SystemExit(f"{path}: no checkpoint tensor matches")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    a = ap.parse_args()
    base, ad, out = Path(a.base), Path(a.adapter), Path(a.out)
    t0 = time.time()
    cfg = json.load(open(ad / "adapter_config.json"))
    assert not cfg.get("use_rslora") and not cfg.get("use_dora") and not cfg.get("rank_pattern") and not cfg.get("alpha_pattern")
    scale = cfg["lora_alpha"] / cfg["r"]
    w = load_file(ad / "adapter_model.safetensors")
    pre = "base_model.model."
    mods = sorted({k[len(pre): k.index(".lora_")] for k in w})
    assert all(k.startswith(pre) and (".lora_A." in k or ".lora_B." in k) for k in w), "unexpected tensors in the adapter"
    fp = json.load(open(ad / "fingerprint.json"))
    shards = sorted(base.glob("*.safetensors"))
    keys, where = {}, {}
    for f in shards:
        with safe_open(f, "pt") as sf:
            for k in sf.keys():
                keys[k] = sf.get_slice(k).get_shape()
                where[k] = f

    def starts_like(k, m):  # does checkpoint tensor k begin with the values module m was trained on?
        with safe_open(where[k], "pt") as sf:
            return [float(v) for v in sf.get_slice(k)[0:1].flatten()[:8].float()] == fp[m]

    target = {}
    for m in mods:
        A, B = w[f"{pre}{m}.lora_A.weight"], w[f"{pre}{m}.lora_B.weight"]
        k = find(m, (B.shape[0], A.shape[1]), keys, lambda k: starts_like(k, m))
        assert k not in target, f"{k} matched twice"
        target[k] = m
    print(f"{len(mods)} adapted modules matched to checkpoint tensors, e.g. {mods[0]} -> {next(iter(target))}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    kind = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    done, changed, total, d2, e2 = 0, 0, 0, 0.0, 0.0
    for f in shards:
        T = load_file(f)
        for k in [k for k in T if k in target]:
            m = target[k]
            W = T[k]
            got = [float(v) for v in W.flatten()[:8].float()]
            assert got == fp[m], f"{k} is not the tensor {m} was trained on ({got[:3]} vs {fp[m][:3]})"
            delta = (w[f"{pre}{m}.lora_B.weight"].float() @ w[f"{pre}{m}.lora_A.weight"].float()) * scale
            new = (W.float() + delta).to(kind)
            moved = new.float() - W.float()
            changed += int((moved != 0).sum())
            total += W.numel()
            d2 += float((delta ** 2).sum())
            e2 += float(((moved - delta) ** 2).sum())
            T[k] = new
            done += 1
        save_file(T, out / f.name, metadata={"format": "pt"})
        print(f"  {f.name}: {done}/{len(target)} merged, {time.time() - t0:.0f}s", flush=True)
    assert done == len(target), f"only {done} of {len(target)} updates were applied"
    assert changed > 0, "no weight changed: the adapter is empty or was rounded away entirely"
    for f in base.iterdir():
        if f.is_file() and f.suffix != ".safetensors" and f.name != ".complete" and f.stat().st_size < 200e6:
            shutil.copy2(f, out / f.name)
    print(f"== merged {done} updates as {a.dtype} in {time.time() - t0:.0f}s: {changed / total:.1%} of the adapted weights "
          f"changed; rounding error is {(e2 / max(d2, 1e-30)) ** 0.5:.1%} of the update's size", flush=True)
    (out / ".complete").touch()


if __name__ == "__main__":
    main()
