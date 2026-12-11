"""Diagnostic for the subproblem experiment: put the ladder in the prompt instead of in the weights (no training).

For each hard problem that has a subproblem set (data/sub_<bench>_<idx>.json, written by pm.subproblems), builds one
prompt that lists the 32 subproblems with the frontier model's answers, easiest first, and then asks the hard problem.
Five sets, each a benchmark file pm.budget_eval can run:
  data/lad_a.json   statements and answers only
  data/lad_r.json   the same plus the frontier model's one-line note on what each subproblem practises ("role")
  data/lad_x.json   control: statements and answers of ANOTHER hard problem's ladder (the next one in HARD), same
                    wording around it. Shows whether any 32 solved warm-ups help, or only the matching ones.
  data/lad_q.json   the matching statements with no answers. Shows whether the given answers matter.
  data/lad_t.json   only the 8 hardest subproblems (25-32), with answers. Shows whether the top of the ladder carries it.
Row ids are lad_a/<bench>_<idx>; the answer is the hard problem's own key.

If the unchanged model still fails with the whole ladder in front of it, the ladder does not contain the step it is
missing and no fine-tune on it can help. If it now succeeds, the ladder is good and the fine-tune failed to carry it.

Usage: uv run python -m pm.ladder_prompt            (writes both files, prints prompt lengths in tokens)
Then (GPU): PM_SERVED=base82 PM_CTX=90112 PM_MAXLEN=90112 PM_MAXTOK=80652 ... slurm/pm_job.sh pm.budget_eval \
            --label base82 --benches lad_a,lad_r --n 32 --caps 32768
PM_MAXTOK keeps the room to think at the 80,652 generated tokens of every other 81,920-context run; the larger
context only makes room for the longer prompt.
"""

import json

from pm.common import BOX_INSTR, DATA, load_bench

HARD = ["hmmt_feb_2026/7", "aime_2026/15", "hmmt_feb_2026/20", "hmmt_nov_2025/28", "hmmt_nov_2025/10",
        "hmmt_feb_2026/33", "hmmt_feb_2026/18"]
INTRO = ("Below are {n} warm-up problems with their correct answers, ordered from easiest to hardest. They were "
         "written to build up, step by step, the ideas needed for the final problem at the end. The warm-up answers "
         "are given and are correct; you do not need to re-derive them. Use them however helps, then solve the "
         "final problem.")


INTRO_Q = ("Below are {n} warm-up problems, ordered from easiest to hardest. They were written to build up, step by "
           "step, the ideas needed for the final problem at the end. Their answers are not given and you do not need "
           "to solve them. Use them however helps, then solve the final problem.")


def build(pid: str, roles: bool = False, ladder_of: str | None = None, answers: bool = True, top: int = 0) -> dict:
    bench, idx = pid.split("/")
    hard = next(r for r in load_bench(bench) if r["id"] == pid)
    name = f"{bench}_{idx}"
    src = (ladder_of or pid).replace("/", "_")
    subs = sorted(json.load(open(DATA / f"sub_{src}.json")), key=lambda r: int(r["problem_idx"]))[-top:]
    parts = [(INTRO if answers else INTRO_Q).format(n=len(subs))]
    for k, r in enumerate(subs, 1):
        s = f"Warm-up {k}. {r['problem'].strip()}"
        if answers:
            s += f"\nAnswer: {r['answer']}"
        if roles:
            s += f"\nWhat it practises: {r['role'].strip()}"
        parts.append(s)
    parts.append("Final problem. " + hard["problem"].strip())
    return {"problem_idx": name, "problem": "\n\n".join(parts), "answer": hard["answer"], "source": pid}


def main():
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tok = get_tokenizer("Qwen/Qwen3.5-9B")
    nxt = {p: HARD[(i + 1) % len(HARD)] for i, p in enumerate(HARD)}
    sets = {"lad_a": lambda p: build(p), "lad_r": lambda p: build(p, roles=True),
            "lad_x": lambda p: build(p, ladder_of=nxt[p]), "lad_q": lambda p: build(p, answers=False),
            "lad_t": lambda p: build(p, top=8)}
    for tag, f in sets.items():
        rows = [f(p) for p in HARD]
        json.dump(rows, open(DATA / f"{tag}.json", "w"), indent=1)
        n = [len(tok.encode(r["problem"] + "\n\n" + BOX_INSTR)) for r in rows]
        print(f"data/{tag}.json: {len(rows)} prompts, {min(n)}-{max(n)} tokens (plus the chat template)")


if __name__ == "__main__":
    main()
