"""Derive a shorter-context baseline from cached long-context samples, with no new sampling.

Generation is autoregressive, so a sample drawn with a 64k budget and cut at T tokens has exactly
the distribution of a sample drawn with a T-token budget. We reload each cached 64k sample's
tokens, cut them at T = ctx - 1268 (the baseline's budget rule), decode and regrade.

Usage: uv run python -m pm.derive_cap --model Qwen/Qwen3.5-9B --ctx 32768 --tag q35c32_
"""

import argparse
import hashlib
import json

from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from pm.baseline import user_msg
from pm.common import CACHE, CTX, DEFAULT_SAMPLING, FTAG, RENDERER, RUNS, SAMPLING, grade, load_bench, split_thinking


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--tag", default="q35c32_")
    ap.add_argument("--benches", default="hmmt_nov_2025,aime_2026,hmmt_feb_2026")
    a = ap.parse_args()
    tok = get_tokenizer(a.model)
    rend = renderers.get_renderer(RENDERER[a.model], tok)
    src_max = CTX[a.model] - 1268
    cap = a.ctx - 1268
    params = SAMPLING.get(a.model, DEFAULT_SAMPLING)
    stop = rend.get_stop_sequences()
    for b in a.benches.split(","):
        src = {json.loads(l)["id"]: json.loads(l) for l in open(RUNS / f"baseline_{FTAG[a.model]}{b}.jsonl")}
        out = []
        for r in load_bench(b):
            toks = rend.build_generation_prompt(user_msg(r["problem"])).to_ints()
            h = hashlib.sha256(json.dumps([a.model, toks, params, src_max, str(stop), ""]).encode()).hexdigest()[:24]
            cached = [json.loads(l) for l in open(CACHE / h[:2] / f"{h}.jsonl")]
            n = len(src[r["id"]]["samples"])
            assert len(cached) >= n, (r["id"], len(cached), n)
            samples = []
            for c, orig in zip(cached[:n], src[r["id"]]["samples"]):
                assert c["n_tokens"] == orig["n_tokens"], r["id"]  # same samples, same order
                st = c["tokens"][:cap]
                text = tok.decode(st, skip_special_tokens=False)
                for t in ["<|im_end|>", "<|endoftext|>"]:
                    text = text.replace(t, "")
                _, final = split_thinking(text)
                ans, ok = grade(final or text, r["answer"])
                samples.append({"answer": ans, "correct": ok, "n_tokens": len(st), "truncated": len(st) >= cap,
                                "final": final[-3000:]})
            out.append({"id": r["id"], "gt": r["answer"], "samples": samples})
        with open(RUNS / f"baseline_{a.tag}{b}.jsonl", "w") as f:
            for x in out:
                f.write(json.dumps(x) + "\n")
        S = [s for x in out for s in x["samples"]]
        print(f"{b}: pass@1 {sum(s['correct'] for s in S)/len(S):.3f}  mean tok {sum(s['n_tokens'] for s in S)/len(S):.0f}  "
              f"truncated {sum(s['truncated'] for s in S)/len(S):.3f}")


if __name__ == "__main__":
    main()
