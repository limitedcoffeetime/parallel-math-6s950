"""Subproblem curriculum for problems the unchanged model never solves (the PI's idea, Nov 17 2026).

For each hard problem a much stronger model (a) solves it, which shows the problem is not impossible and that our
answer key is right, and (b) writes --n simpler stand-alone problems that build up to it. The 9B model then votes on
those subproblems and is fine-tuned on the samples that agree with its own vote (pm.ttrl_round), and the student is
tested on the original problem.

Runs on the Mac: no GPU. Calls the OpenAI Responses API (OPENAI_API_KEY from the environment; only the public
contest problem is sent). Raw replies are kept in runs/subproblems/raw so nothing is paid for twice.

Writes data/sub_<bench>_<idx>.json in the load_bench format (problem_idx, problem, answer) for each hard problem the
strong model answered as the key does, and data/subproblems.json with the audit of every problem asked.
The subproblem answers are the strong model's own and unchecked: audit only, never used to pick training samples.

Usage: PM_BACKEND=vllm uv run python -m pm.subproblems --ids aime_2026/15,hmmt_feb_2026/33
"""

import argparse
import concurrent.futures as cf
import json
import os
import urllib.request

from pm.common import DATA, RUNS, grade, load_bench

RAW = RUNS / "subproblems" / "raw"

PROMPT = """Below is a mathematics competition problem that a small language model cannot solve: it gets it wrong on \
every one of dozens of attempts. I want to teach that model the problem by practice on easier problems.

1. Solve the problem yourself. Give the final answer exactly, in the form the problem asks for.
2. Write {n} new problems, each clearly simpler than the original, that together build up the ideas and skills needed \
to solve it. Good kinds: the same question with smaller numbers or fewer cases; one step or lemma of the solution \
turned into a question of its own; an easier variant of the same structure; a direct exercise on the key technique.

Rules for the {n} problems:
- Each is fully self-contained: it states everything it needs and never mentions the original problem or another \
problem in the list.
- Each has one exact final answer (a number or a closed-form expression), and you give that answer.
- None is the original problem or a restatement of it, and none asks for the original problem's final quantity.
- They are ordered from easiest to hardest. The easiest should be routine; the hardest should still be clearly easier \
than the original.
- Write mathematics in LaTeX with $...$, in the style of the original.

PROBLEM:
{problem}"""

SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["solution_sketch", "final_answer", "subproblems"],
    "properties": {
        "solution_sketch": {"type": "string", "description": "the key steps of your solution, briefly"},
        "final_answer": {"type": "string", "description": "the original problem's final answer only, in LaTeX, no words"},
        "subproblems": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["problem", "answer", "role"],
            "properties": {"problem": {"type": "string"},
                           "answer": {"type": "string", "description": "final answer only, in LaTeX, no words"},
                           "role": {"type": "string", "description": "which idea or step of the original this practises"}}}},
    },
}


def ask(model, effort, n, row):
    f = RAW / f"{row['id'].replace('/', '_')}__{model}__{effort}__{n}.json"
    if f.exists():
        return json.load(open(f))
    body = {"model": model, "reasoning": {"effort": effort},
            "input": PROMPT.format(n=n, problem=row["problem"]),
            "text": {"format": {"type": "json_schema", "name": "curriculum", "strict": True, "schema": SCHEMA}}}
    req = urllib.request.Request("https://api.openai.com/v1/responses", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                                          "Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=3000))
    assert d.get("status") == "completed", (row["id"], d.get("status"), d.get("error"), d.get("incomplete_details"))
    RAW.mkdir(parents=True, exist_ok=True)
    json.dump(d, open(f, "w"))
    return d


def text(d):
    return "".join(c.get("text", "") for o in d["output"] if o.get("type") == "message" for c in o["content"])


def main(a):
    rows = {r["id"]: r for b in sorted({i.split("/")[0] for i in a.ids}) for r in load_bench(b)}
    todo = [rows[i] for i in a.ids]
    with cf.ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda r: ask(a.model, a.effort, a.n, r), todo))
    audit, cost = {}, 0.0
    for r, d in zip(todo, res):
        out = json.loads(text(d))
        u = d["usage"]
        cost += u["input_tokens"] * a.price_in / 1e6 + u["output_tokens"] * a.price_out / 1e6
        _, ok = grade(f"\\boxed{{{out['final_answer']}}}", r["answer"])
        subs = out["subproblems"]
        name = "sub_" + r["id"].replace("/", "_").replace("-", "_")
        audit[r["id"]] = {"key": r["answer"], "strong_answer": out["final_answer"], "strong_right": bool(ok),
                          "n_sub": len(subs), "bench": name if ok else None, "sketch": out["solution_sketch"],
                          "output_tokens": u["output_tokens"],
                          # leak check: subproblems whose answer is the original's answer
                          "sub_with_original_answer": sum(grade(f"\\boxed{{{s['answer']}}}", r["answer"])[1] for s in subs)}
        if ok:
            json.dump([{"problem_idx": k + 1, "problem": s["problem"], "answer": s["answer"].strip().strip("$").strip(), "role": s["role"]}
                       for k, s in enumerate(subs)], open(DATA / f"{name}.json", "w"), indent=1, ensure_ascii=False)
        print(f"{r['id']:18s} key {r['answer'][:28]:28s} strong model {out['final_answer'][:28]:28s} "
              f"{'RIGHT' if ok else 'differs'}  subproblems {len(subs)}  with the original's answer "
              f"{audit[r['id']]['sub_with_original_answer']}  output tokens {u['output_tokens']}")
    old = json.load(open(DATA / "subproblems.json")) if (DATA / "subproblems.json").exists() else {"problems": {}}
    old["problems"].update(audit)
    old.update(model=a.model, effort=a.effort, n=a.n)
    json.dump(old, open(DATA / "subproblems.json", "w"), indent=1, ensure_ascii=False)
    print(f"strong model right on {sum(x['strong_right'] for x in audit.values())} of {len(audit)}; "
          f"API cost of these replies about ${cost:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=lambda s: s.split(","), required=True, help="problem ids, e.g. aime_2026/15")
    ap.add_argument("--model", default="gpt-6.2-astra")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--price_in", type=float, default=8.0, help="$ per million input tokens (list price Nov 2026)")
    ap.add_argument("--price_out", type=float, default=40.0)
    main(ap.parse_args())
