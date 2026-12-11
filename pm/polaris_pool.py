"""Build the candidate pool for the keyless screen from Polaris-53K's hardest bins (0/8 and 1/8: the pass rate of
Polaris's own reference model; in the RSA pilot our model's two samples disagreed on 16% / 14% of those and only 8%
of bin 2/8), with the same quality step as pm.aime_pool (s1, arXiv 2501.19393 section 2.2) plus
the junk that is specific to Polaris: logic puzzles with word answers ("tesla model 3"), yes/no and multiple-choice
questions (two samples agree by luck), proofs, translation tasks, prompts that carry their own answer-format
instruction, and answers too long or too wordy to compare reliably.

The answer key is kept for auditing only: nothing downstream of the screen uses it.

Order: the RSA pilot's 30 problems first when they pass the filters (their samples are already cached), then a
seeded random sample up to --n.

Writes data/polaris_pool.jsonl and prints what was dropped and why. Usage: python -m pm.polaris_pool --n 2000
"""

import argparse
import json
import random
import re
from collections import Counter

import pandas as pd

from pm.aime_pool import FIGURE, eval_ngrams, ngrams, words
from pm.common import DATA
from pm.rsa_data import eval_texts, pick

DIFFS = ["0/8", "1/8", "2/8"]  # what the pilot drew from
HARD = ["0/8", "1/8"]  # what the random part of the pool draws from
PROOF = re.compile(r"\b(prove|show) that\b|\bprove\b", re.I)
CHOICE = re.compile(r"\(A\).*\(B\)|\bA\)\s.*\bB\)\s|\\textbf\{\(A\)|\bwhich of the following\b", re.S | re.I)
OTHER = re.compile(r"\b(in|of|from|to) (problem|question|part) \(?\d+\)?|\b(previous|preceding) (problem|question)", re.I)
OWN_INSTR = re.compile(r"boxed|step by step|answer directly|translat|in the format", re.I)


def answer_kind(a):
    s = a.strip()
    if re.fullmatch(r"-?\d+", s):
        return "int"
    if re.fullmatch(r"-?\d*\.\d+", s):
        return "decimal"
    if s.lower() in ("true", "false", "yes", "no"):
        return "yes/no"
    if re.fullmatch(r"[A-Ea-e]", s) or "\\textbf{(" in s:
        return "choice letter"
    if re.search(r"[A-Za-z]{3,}", re.sub(r"\\[a-zA-Z]+", "", s)) or "\\text" in s:
        return "words"
    return "expr"


def main(a):
    df = pd.read_parquet(DATA / "threadweaver/polaris-data-53K.parquet")
    df = df[df.difficulty.isin(DIFFS)]
    ev_text, ev = eval_texts(), eval_ngrams()
    aime = [json.loads(l) for l in open(DATA / "aime_pool.jsonl")]
    aime_keys = {" ".join(words(r["problem"])) for r in aime}
    why, keep, seen = Counter(), {}, set()
    for _, r in df.iterrows():
        q, ans = r["prompt"][0]["content"].strip(), str(r["reward_model"]["ground_truth"]).strip()
        k = answer_kind(ans)
        if k not in ("int", "decimal", "expr"):
            why[f"answer is {k}"] += 1
        elif len(ans) > 40:
            why["answer longer than 40 characters"] += 1
        elif OWN_INSTR.search(q):
            why["prompt carries its own instruction (boxed / step by step / translate)"] += 1
        elif CHOICE.search(q):
            why["multiple choice"] += 1
        elif PROOF.search(q):
            why["proof"] += 1
        elif OTHER.search(q):
            why["refers to another problem"] += 1
        elif FIGURE.search(q) and "[asy]" not in q and "\\begin{array}" not in q:
            why["refers to a figure that isn't in the text"] += 1
        elif not 40 <= len(q) <= 3000:
            why["shorter than 40 or longer than 3000 characters"] += 1
        else:
            key, g = " ".join(words(q)), ngrams(q)
            n_ev = len(g & ev)
            if key in seen:
                why["duplicate"] += 1
            elif key in aime_keys:
                why["already in the AIME pool"] += 1
            elif " ".join(q.split())[:200] in ev_text or n_ev >= 8 or n_ev >= 0.25 * max(len(g), 1):
                why["overlap with an eval benchmark"] += 1
            else:
                seen.add(key)
                keep[f"polaris/{r['extra_info']['index']}"] = {
                    "id": f"polaris/{r['extra_info']['index']}", "problem": q, "answer": ans,
                    "difficulty": r["difficulty"]}
    print(f"{len(df)} Polaris problems in bins {DIFFS} -> {len(keep)} pass the filters")
    for k, v in why.most_common():
        print(f"  dropped {v:5d}: {k}")
    # the pilot's problems first (exactly as the pilot sent them, so the cache hits), then a random sample
    pilot = [r for r in pick(30, seed=1, diffs=DIFFS) if r["id"] in keep and keep[r["id"]]["problem"] == r["problem"].strip()]
    first = {r["id"] for r in pilot}
    rest = [keep[i] for i in sorted(keep) if i not in first and keep[i]["difficulty"] in HARD]
    random.Random(a.seed).shuffle(rest)
    out = ([keep[r["id"]] for r in pilot] + rest)[: a.n]
    with open(DATA / "polaris_pool.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(out)} to data/polaris_pool.jsonl ({len(pilot)} of the pilot's 30 first)")
    print("  by difficulty:", dict(sorted(Counter(r["difficulty"] for r in out).items())))
    print("  by answer kind:", dict(Counter(answer_kind(r["answer"]) for r in out)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
