# Step 1: Do LLM teams beat majority vote at equal compute?

**Setup:** Qwen3-8B (thinking mode) via Tinker. Contest problems from after the model's release: HMMT Nov 2025, AIME 2026 and HMMT Feb 2026, 93 problems in all. Spend for this step: about $74.

## Answer

No. No team method beats plain majority vote over independent samples given the same number of generated tokens.

- Every gap is within about 3 points of zero.
- Every 95% confidence interval includes zero, except the 8-solution aggregator, which is significantly worse.
- The result holds on each benchmark separately and on the hard subset.

At equal latency the team methods do worse still. They run in stages one after another, while all majority-vote samples run at the same time.

| Method | Accuracy | Generated tokens per problem | Majority vote at same tokens | Gap [95% CI] | Critical path (tokens) |
|---|---|---|---|---|---|
| Single sample | 54.4% | 18.0k | — | — | 18.0k |
| Aggregate 4 solutions | 62.6% | 80.6k | 62.8% | −0.1 [−2.7, +2.6] | 30.4k |
| Aggregate 8 solutions | 62.4% | 150.7k | 65.6% | **−3.2 [−6.6, −0.2]** | 30.3k |
| Debate, 4 agents × 2 rounds | 64.8% | 105.5k | 64.0% | +0.8 [−1.2, +2.7] | 32.7k |
| Planner → 4 strategy workers → joiner | 61.6% | 79.7k | 62.7% | −1.1 [−4.2, +1.7] | 30.8k |
| RSA, 8 candidates, 1 round | 66.7% | 210.9k | 67.0% | −0.3 [−2.7, +2.2] | 36.5k |
| RSA, 8 candidates, 2 rounds | 68.8% | 269.0k | 68.2% | +0.6 [−3.4, +5.1] | 47.5k |

RSA is recursive self-aggregation: a group of 8 solutions, with each new solution written by aggregating 4 of the current ones.

The majority-vote baseline is maj@k from 16 independent samples per problem, interpolated to each method's token budget. The confidence intervals come from a paired bootstrap over problems. "Generated tokens" counts every sampled token across all calls, including the solver samples a method consumes. Prefill is not counted, and team methods use more of it, so counting it would only make them look worse.

Reference curve:

| k | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Majority vote maj@k | 54.4% | 57.4% | 62.3% | 65.4% | 69.1% |
| Oracle pass@k | 54.4% | 62.6% | 68.9% | 73.7% | 76.3% |

## Why teams don't help

- **The aggregator is a fancier majority vote.** Compared with a vote over its own inputs, 4-way aggregation fixed 14 wrong majorities and broke 11 right ones, out of 372 runs. In 28 runs it saw at least one correct candidate and still answered wrong.
- **RSA does make each sample better, but not the vote.** Per-sample accuracy climbs from 54.4% to 63.8% to 66.9% over the rounds. The majority over the group barely moves (65.6% to 66.7% to 68.8%), and RSA spends 15 samples' worth of tokens. The model is mostly converging on what the vote would have picked anyway.
- **There is headroom that no method captures.** Oracle pass@16 is 76.3% versus maj@16 of 69.1%. The correct answer is often among the samples, but in the minority, and neither voting nor model-written aggregation recovers it.

## What the papers do and don't claim (from reading them in full)

Step 1 did not test these trained models; it tested teams of an untrained model. Only APR compares against majority vote at equal compute, and only on Countdown. Neither math paper does.

- **Parallel-R1 (2509.07980):** trained Qwen3-4B-Base with SFT then RL, with a 3k-token response cap. It reports gains over a GRPO baseline, not over voting.
- **ThreadWeaver (2512.07843):** trained Qwen3-8B with SFT then RL. Accuracy is the same as sequential (71.9 vs 72.2 average); the gain is 1.14–1.22× lower latency.
- **APR (2504.15466):** a 228M-parameter model trained from scratch on Countdown, a number puzzle, not math. It beats SoS+ (the paper's serialized-search baseline) + cons@n (majority vote over n samples) at equal total tokens on Countdown.

## Prompted parallel format doesn't work without training

- **Thinking mode:** given Parallel-R1's prompt, Qwen3-8B produced 0 parallel blocks in 12 attempts.
- **Thinking off:** it uses the format, but accuracy drops from 42% to 17% on the same problems.

This matches both papers: Parallel-R1 got 0% well-formed traces from prompting on DAPO-level problems, and ThreadWeaver needed SFT. Replicating any of the three papers requires fine-tuning.

## Checks and limitations

- **Contamination.** A partial-prompt probe, after Wu et al. 2025: give the first 60% of the problem and greedy-decode. It found no memorization on any AIME or HMMT set from 2024 to 2026: ROUGE-L 0.20–0.30 and exact match 0. Answering directly with no work scored about 0%. MATH-500, the control set, shows a weak signal. See `runs/contamination_*.json`.
- **Grading.** Done with sympy and math-verify. I hand-audited the near-miss wrong answers and found no false negatives.
- **32k context cap.** This is the main limitation. 14.7% of samples hit Tinker's 32k limit for Qwen3-8B before answering. Several hard problems are solved when the model finishes, but it usually doesn't. Every method faces the same cap. A 64k model, such as Qwen3.5-9B on Tinker, might change the picture on the hardest problems.
- **Older contests, for comparison with published numbers.** AIME 2025 single-sample accuracy is 63.7% and HMMT Feb 2025 is 41.7%. ThreadWeaver reports 61.6% on AIME25 for its sequential Qwen3-8B RL baseline.
- **Scope.** This tests only inference-time teams of one model. Whether training changes the picture is the next question.

## Implication for steps 2–3

At inference time, team structure buys nothing beyond what voting already gets from the same tokens. One thing is still worth testing: RSA raises single-sample accuracy from 54% to 67%. If that quality can be distilled into one model that answers in a single pass, the result is a real gain at 1× compute, which voting cannot give.

The test needs a control: fine-tune on an equal number of correct ordinary samples (rejection-sampling fine-tuning, RFT). The distilled model has to beat that control to show the team structure taught it something.

## Reproduce

```bash
uv run python -m pm.contamination Qwen/Qwen3-8B
uv run python -m pm.baseline --benches aime_2026,hmmt_feb_2026,hmmt_nov_2025 --n 16
./run_methods.sh
uv run python -m pm.analyze
```

All samples are cached under `runs/raw/`, so reruns cost nothing.
