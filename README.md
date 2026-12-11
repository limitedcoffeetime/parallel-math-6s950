# parallel-math (6.S950 course copy)

Can extra test-time compute make a small reasoning model better at competition
math, and can that gain be trained back into a single sample?

This is a copy of my research repository made for the 6.S950 final project
(Fall 2026). The one-page summary submitted with it states the claim, evidence
and limits. Model: Qwen3.5-9B (and Qwen3-8B in the first two steps).

## Where the evidence is

| Question | Report | Result files |
|---|---|---|
| Do teams of one model beat majority vote at equal tokens? (Qwen3-8B, 32k) | `REPORT_step1.md` | `runs/summary.json` |
| Does ThreadWeaver-style parallel reasoning replicate and beat voting? | `REPORT_step2_threadweaver.md` | `runs/tw_summary.json` |
| Can a team-informed teacher be distilled into one model? | `REPORT_step2_distill.md` | `runs/student_summary.json` |
| With a 64k context, does a team beat voting? | `REPORT_step3_q35_64k.md` | `runs/summary_q35.json` |
| Is that gain from the model or the context? | `REPORT_step3b_q35_32k_ablation.md` | `runs/summary_q35c32.json` |
| Can short rewrites teach the model to think less? | `REPORT_step4_thinking_budget.md` | `runs/budget_report.json`, `runs/budget_vote.json`, `runs/split_report.json` |
| Does training on vote-agreeing answers help one sample? | `pm/ttrl_round.py`, `pm/ttrl_control.py` | `runs/ttrl_r1_lr3_result.json` |
| Can a staircase of easier problems reach never-solved problems? | `talks/second-talk/` (December talk), `pm/subproblems.py`, `pm/ladder_*.py` | figures in the talk |

## Rerun the team-versus-vote comparison

The per-sample tables for steps 3 and 3b are included, so this needs no GPU:

```bash
uv sync
uv run python -m pm.analyze --tag q35_ --out /tmp/summary_q35.json      # 64k context
uv run python -m pm.analyze --tag q35c32_ --out /tmp/summary_q35c32.json # capped at 32k
```

## What this copy leaves out

- **Raw model samples** (about 16 GB) and LoRA adapters. Only summaries and the
  per-sample tables for steps 3 and 3b are here.
- **Benchmark data.** Contest problems and training pools are not redistributed.
  Sources are named in the reports and in `pm/aime_pool.py`, `pm/polaris_pool.py`.
- **Cluster job scripts and logs.** The `slurm/` scripts the reports mention are
  specific to the lab cluster the jobs ran on.
- **Git history** of the research repository.

Code under `pm/` was written with Claude Code. Each module's docstring says what
it does, how to run it, and where an idea came from.
