# Step 2b: Can a team be distilled into one model?

**Question:** RSA raises Qwen3-8B's per-sample accuracy from 54% to 67% on the 93 hard problems (step 1), at about 15× the tokens. Can a single model learn to solve problems the way the team does, at 1× the tokens?

**Answer: no, not with the methods tested.** Neither self-distillation teacher beat the plain fine-tuning control. Both were significantly worse than the base model, and the team teacher was no better than a teacher that only knows the answer.

## Setup

- **Training problems:** 1,000 problems from Polaris-53K, at difficulty 0/8–4/8 by Polaris's own pass rates. They are deduplicated against every eval set. Qwen3-8B solves 61% of them per sample.
- **Team data:** 8 independent Qwen3-8B solutions per problem, which are RSA's round-0 candidates.
- **Three students:** Qwen3-8B with LoRA rank 32, lr 1e-4, 1 epoch over the same 1,000 problems, all on Tinker.
  - **RFT (control):** ordinary fine-tuning on up to 2 of the model's own correct solutions per problem. That is 1,575 examples from 817 problems.
  - **SDFT, answer teacher:** on-policy self-distillation (Shenfeld et al. 2026). The student samples 2 solutions per problem with the problem alone. The frozen base model scores every token of each solution, with the correct answer added to its prompt. The student is trained toward the teacher's top-20 next-token distribution (forward KL).
  - **SDFT, team teacher:** the same procedure, except the teacher's prompt holds 4 of the team's candidate solutions, some of which may be wrong. This is the actual test. The teacher is told to solve the problem from scratch without mentioning the attempts, so the student isn't pushed to cite solutions it never saw.

I chose SDFT over plain SFT on RSA's aggregator outputs for a specific reason: 97% of those outputs refer to "the solutions provided". A student trained on them learns to cite inputs it doesn't have.

- **Evaluation:** 16 samples per problem on the 93 post-release problems (HMMT Nov 2025, AIME 2026, HMMT Feb 2026) and on AIME 2024. The prompt matches the base baseline, and the 32k context cap applies throughout.

## Results: 93 post-release problems

| Student | Per-sample acc. | vs base [95% CI] | Tokens | Hit 32k | Distinct answers per problem | Oracle pass@16 | maj@16 |
|---|---|---|---|---|---|---|---|
| Base Qwen3-8B | 54.4% | — | 18.0k | 14.7% | 2.98 | 76.3% | 69.1% |
| RFT control | 53.6% | −0.9 [−3.0, +1.1] | 18.1k | 17.3% | 2.77 | 75.3% | 66.7% |
| SDFT, answer teacher | 50.0% | **−4.4 [−7.3, −1.8]** | 16.7k | 12.6% | 3.66 | 69.9% | 57.8% |
| SDFT, team teacher | 50.1% | **−4.4 [−6.7, −2.2]** | 13.5k | 6.2% | 4.41 | 75.3% | 58.7% |

AIME 2024, per-sample: base 74.8%, RFT 74.0%, SDFT-answer 69.6%, SDFT-team 70.6%. The pattern is the same.

At equal tokens against base majority vote, the team student is 4–8 points worse at every vote count from 1 to 16. All of those gaps are significant.

## What happened

1. **The team teacher taught brevity and early commitment, not better reasoning.** The team student's answers got 25% shorter (18.0k to 13.5k tokens). It hits the context limit less than half as often, and it almost always gives an answer (6% no-answer vs 15%). But its answers are more scattered: 4.4 distinct answers per problem vs 3.0. Its oracle pass@16 is unchanged at 75.3% vs 76.3%, so the knowledge is still there. What it lost is the long checking that turns a candidate into a reliable answer, and majority vote suffers most (−10 points at 16 votes).
2. **The mechanism is privileged information.** A teacher that has already seen the answer, or 4 solutions that mostly agree, is confident throughout. It assigns high probability to "this checks out, so the answer is X" at points where the student, without that information, should still be uncertain. Distilling that confidence teaches the student to stop early. The answer-only teacher does the same thing (−4.4 points), so the team's solutions add nothing beyond knowing the answer.
3. **Fine-tuning on the model's own correct samples (RFT) is neutral,** as expected from 1,575 examples drawn from the model's own distribution. It confirms that the training setup itself doesn't hurt the model. The damage comes from the teacher signal.

## Overall conclusion (steps 1–2)

| Claim tested | Result |
|---|---|
| Inference-time teams (aggregation, debate, planner, RSA) beat majority vote at equal tokens | **No.** Every gap is within ±3 points; 8-solution aggregation is significantly worse |
| ThreadWeaver's parallel reasoning (stage-1 SFT) replicates | **Yes:** AIME24 72–75% vs the paper's 74.5% |
| ThreadWeaver beats majority vote or is faster on hard problems | **No:** 3–4 points worse at equal tokens, and no shorter critical path |
| Team reasoning can be distilled into one model | **No:** on-policy distillation from a team-informed teacher is 4.4 points worse than base, the same as an answer-only teacher |

On Qwen3-8B with a 32k context, I found no evidence that multiple LLMs beat one LLM given the same token budget, and no evidence that the team's per-sample gains can be moved into one model. The most robust gain available is still plain majority vote.

## Limitations, and what could change the answer

- **Scale:** 1,000 problems and 31 steps per distillation run. The SDFT paper's gains came from continual-learning tasks, not from improving reasoning. A lower learning rate, or more data, might reduce the harm. It's unlikely to reverse the sign, given the mechanism above.
- **The 32k cap:** 15% of base samples are cut off. A 64k-context model, such as Qwen3.5-9B on Tinker, would give long verification more room. That is the setting where team methods might still help on the hardest problems.
- **Distillation methods not tried:** RL with the team's answer as reward (this amounts to ordinary RLVR, which isn't specific to teams), and SFT on rewritten aggregator traces with the candidate references removed.

## Cost

| Phase | Cost |
|---|---|
| Candidate generation | $77 |
| RFT | $10 |
| SDFT ×2 | $64, plus $12 lost to a checkpointing crash and restart |
| Student evaluation | $55 |
| **Total for this phase** | **about $215** |
| **Project to date** | **about $504 of the $1,800 cap** |

## Reproduce

```bash
uv run python -m pm.rsa_data --n_problems 900 --name rsa_train --diffs 0/8,1/8,2/8 --no_round1 --exclude runs/rsa_pilot.jsonl
uv run python -m pm.rft --name rft
uv run python -m pm.sdft --teacher answer --name sdft_answer
uv run python -m pm.sdft --teacher team --name sdft_team
uv run python -m pm.baseline --model_path tinker://…/sdft_team-s0031 --label sdft_team --benches hmmt_nov_2025,aime_2026,hmmt_feb_2026,aime_2024
uv run python -m pm.tw_analyze --labels student_rft,student_sdft_answer,student_sdft_team --out student_summary.json
```

The checkpoint paths are in `runs/{rft,sdft_answer,sdft_team}/checkpoints.jsonl`.
