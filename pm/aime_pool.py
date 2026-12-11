"""Build the candidate pool for the RSA teacher set from past AIME problems (1983-2023), with s1's quality step
(arXiv 2501.19393 section 2.2): drop problems with formatting issues or references to figures that aren't there,
and drop anything sharing 8-grams with any eval benchmark in data/*.json (s1's decontamination rule), ignoring
stock contest phrasing.

Source: data/aime_1983_2024/AIME_Dataset_1983_2024.csv (Hugging Face di-zhang-fdu/AIME_1983_2024, MIT license).
AIME 2024 is dropped outright: it is one of our eval sets (data/aime_2024*.json).

Writes data/aime_pool.jsonl and prints what was dropped and why.
Usage: python -m pm.aime_pool
"""

import csv
import glob
import json
import re
from collections import Counter

from pm.common import DATA

FIGURE = re.compile(r"\b(figure|figures|diagram|pictured|picture)\b|shown (below|above|at right|at left)", re.I)


def words(t):
    return re.findall(r"[a-z0-9]+", t.lower())


def ngrams(t, n=8):
    w = words(t)
    return {tuple(w[i: i + n]) for i in range(len(w) - n + 1)}


def eval_ngrams():
    """8-grams of every eval problem, minus stock contest phrasing ("where m and n are relatively prime positive
    integers. Find m+n") that appears in 3+ different eval problems and so says nothing about a shared problem."""
    seen = Counter()
    for f in glob.glob(str(DATA / "*.json")):
        for r in json.load(open(f)):
            seen.update(ngrams(str(r.get("problem", ""))))
    return {g for g, c in seen.items() if c < 3}


def main():
    rows = list(csv.DictReader(open(DATA / "aime_1983_2024" / "AIME_Dataset_1983_2024.csv", encoding="utf-8")))
    ev = eval_ngrams()
    why, keep, seen = Counter(), [], set()
    for r in rows:
        q, a = r["Question"].strip(), r["Answer"].strip()
        if r["Year"] == "2024":
            why["AIME 2024 is an eval set"] += 1
            continue
        if not (a.isdigit() and 0 <= int(a) <= 999):
            why[f"answer not an integer 0-999 ({r['ID']}: {a!r})"] += 1
            continue
        if FIGURE.search(q) and "[asy]" not in q and "\\begin{array}" not in q:
            why["refers to a figure that isn't in the text"] += 1
            continue
        if len(q) < 25:
            why["too short / malformed"] += 1
            continue
        key = " ".join(words(q))
        if key in seen:
            why["duplicate"] += 1
            continue
        g = ngrams(q)
        k = len(g & ev)
        # Stock phrasing shares a few consecutive 8-grams ("number of ordered triples (a,b,c) of"); a problem that is
        # actually in an eval set (MATH500 contains old AIME problems) shares a long run or a big part of its text.
        if k >= 8 or k >= 0.25 * max(len(g), 1):
            why["8-gram overlap with an eval benchmark"] += 1
            continue
        seen.add(key)
        keep.append({"id": f"aime/{r['ID']}", "problem": q, "answer": str(int(a)), "year": int(r["Year"])})
    with open(DATA / "aime_pool.jsonl", "w") as f:
        for r in keep:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} AIME problems -> {len(keep)} kept")
    for k, v in why.most_common():
        print(f"  dropped {v:4d}: {k}")


if __name__ == "__main__":
    main()
