"""ThreadWeaver SFT data -> Tinker training units.

ThreadWeaver trains with a prefix-tree (trie) collator: one packed sequence per trajectory in which
each token attends only to its ancestors. Tinker uses ordinary causal attention, so we expand each
trajectory into the same set of root-to-leaf paths and apply loss to each token exactly once,
which gives the same per-token training signal:

  unit 0: the full sequential trajectory (prompt masked), loss on every assistant token.
          This also covers thread 1 of every block, which is a prefix of the full trajectory.
  unit (b, j) for each parallel block b and thread j >= 2:
          context through that block's </Outlines> + "\n<Thread>\n{j}:"  (no loss)
          + thread j's content through "</Thread>"                        (loss)
          This is exactly the prompt the parallel orchestrator gives thread j at inference.

Strings are tokenized whole and loss weights assigned via character offsets, matching how the
inference engine re-encodes its full context string.
"""

import json
import re

import pandas as pd
from transformers import AutoTokenizer

from pm.common import DATA

SRC = DATA / "threadweaver/polaris_data_53K_1_1k_1000samples_v111/sample_964/train.parquet"
MAX_LEN = 32000
ASSIST = "<|im_start|>assistant\n"

THREAD_RE = re.compile(r"<Thread>\n(\d+):")


def units_for(text):
    """Return list of (string, loss_start_char) units."""
    a0 = text.index(ASSIST) + len(ASSIST)
    units = [(text, a0)]
    pos = 0
    while True:
        p = text.find("<Parallel>", pos)
        if p < 0:
            break
        oe = text.find("</Outlines>", p)
        pe = text.find("</Parallel>", p)
        if oe < 0 or pe < 0 or oe > pe:
            pos = p + 1
            continue
        ctx = text[: oe + len("</Outlines>")]
        block = text[oe + len("</Outlines>"): pe]
        # threads: "<Thread>\n{n}:" ... "</Thread>"
        for m in THREAD_RE.finditer(block):
            n = int(m.group(1))
            if n < 2:
                continue
            start = m.end()
            end = block.find("</Thread>", start)
            if end < 0:
                continue
            content = block[start: end + len("</Thread>")]
            prompt = ctx + f"\n<Thread>\n{n}:"
            units.append((prompt + content, len(prompt)))
        pos = pe + 1
    return units


def build(tok_name="Qwen/Qwen3-8B"):
    tok = AutoTokenizer.from_pretrained(tok_name)
    df = pd.read_parquet(SRC)
    out = []
    dropped = 0
    for i, row in df.iterrows():
        text = row["qwen_text"].rstrip("\n")
        if not text.endswith("<|im_end|>"):
            text = text  # keep as is
        us = []
        too_long = False
        for s, c0 in units_for(text):
            enc = tok(s, return_offsets_mapping=True, add_special_tokens=False)
            ids = enc["input_ids"]
            if len(ids) > MAX_LEN:
                too_long = True
                break
            w = [1.0 if st >= c0 else 0.0 for st, _ in enc["offset_mapping"]]
            us.append({"ids": ids, "w": w})
        if too_long:
            dropped += 1
            continue
        out.append({"uuid": row["uuid"], "units": us})
    return out, dropped


if __name__ == "__main__":
    data, dropped = build()
    n_units = sum(len(x["units"]) for x in data)
    tot = sum(len(u["ids"]) for x in data for u in x["units"])
    loss = sum(sum(u["w"]) for x in data for u in x["units"])
    full = sum(len(x["units"][0]["ids"]) for x in data)
    print(f"trajectories {len(data)} (dropped {dropped} > {MAX_LEN} tokens); units {n_units}")
    print(f"tokens per epoch: total {tot/1e6:.1f}M (full trajectories {full/1e6:.1f}M), loss tokens {loss/1e6:.1f}M")
    print(f"train $ per epoch at $0.44/M: {tot*0.44/1e6:.1f}")
    json.dump(data, open(DATA / "threadweaver/units.json", "w"))
