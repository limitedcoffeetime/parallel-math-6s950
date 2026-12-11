# Step 3: With 64k context, does a team beat majority vote?

**Why:** on Qwen3-8B, 15% of samples hit Tinker's 32k context cap before answering. Long checking is exactly what a team might add, so the cap could have hidden a real gain. This step reruns the main comparisons on **Qwen3.5-9B, which has a 64k context on Tinker**.

**Setup:**
- Same 93 post-release problems (HMMT Nov 2025, AIME 2026, HMMT Feb 2026) and the same prompts and grading as step 1.
- Sampling: temperature 1.0, top-p 0.95, top-k 20, which is the model card's thinking-mode setting. Tinker has no presence penalty. In a pilot this beat temperature 0.6 (97% vs 90% on 10 problems).
- Baseline: 32 independent samples per problem, max 64,268 tokens each.
- Three team methods: the one closest to voting on Qwen3-8B (4-way aggregation), the best performer (4-agent debate) and the most promising (RSA with 8 candidates, 4 per aggregation, 2 rounds). The 8-way aggregator and the planner were dropped because both did worse on Qwen3-8B.

## Answer

**Yes, for RSA, though modestly.** RSA beats majority vote at equal generated tokens by 2.3 points [95% CI +0.4, +4.6], one-sided bootstrap p = 0.006. That survives a correction for testing three methods (98.3% CI [+0.1, +5.2]).

- It is ahead on all three benchmarks.
- It beats voting on 10 problems and loses on 1.
- The gain is concentrated on the hard problems: +9.0 points on the 24 where a single sample is right at most half the time.

Debate and one-step aggregation do not beat voting.

| Method (93 problems) | Accuracy | Tokens / problem | Majority vote at same tokens | Gap [95% CI] | Hard subset gap | Critical path |
|---|---|---|---|---|---|---|
| Single sample | 75.6% | 37.9k | — | — | — | 37.9k |
| Aggregate 4 solutions | 80.1% | 183k | 83.8% | **−3.7 [−6.5, −1.2]** | −5.5 | 75k |
| Debate, 4 agents × 2 rounds | 85.8% | 277k | 85.2% | +0.6 [−0.8, +2.0] | +2.2 | 81k |
| RSA, 8 candidates, 1 round | 88.2% | 552k | 86.8% | +1.4 [−0.4, +3.3] | +5.3 | 87k |
| **RSA, 8 candidates, 2 rounds** | **89.8%** | 774k | 87.5% | **+2.3 [+0.4, +4.6]** | **+9.0** | 123k |

RSA's gap on each benchmark: AIME 2026 +3.4, HMMT Feb 2026 +1.7, HMMT Nov 2025 +2.1.

Majority-vote reference (32 samples per problem):

| k | 1 | 2 | 4 | 8 | 16 | 20 | 32 |
|---|---|---|---|---|---|---|---|
| maj@k | 75.6% | 79.8% | 83.2% | 85.3% | 86.9% | 87.4% | 88.2% |
| Oracle pass@k | 75.8% | 81.5% | 85.9% | 89.1% | 90.7% | 90.9% | 91.4% |

## What changed from Qwen3-8B at 32k

- **The same method that failed now works.** On Qwen3-8B, RSA's gap was +0.6 [−3.4, +5.1]. Here it is +2.3 [+0.4, +4.6]. RSA's group majority rises 84.4% → 88.2% → 89.8% over two rounds, against 65.6% → 66.7% → 68.8% on Qwen3-8B. Its final accuracy (89.8%) comes close to the oracle at the same budget: 90.9% of problems have a correct answer somewhere among 20 samples.
- **One aggregation step still fails.** The 4-way aggregator again breaks more right majorities than it fixes: it fixed 8 wrong majorities and broke 14 right ones, out of 372 runs. RSA's gain comes from keeping a group of 8 and recombining it over two rounds, not from any single aggregation.
- **Answers are long.** The mean sample is 37.9k tokens, and 18.8% still hit 64k. With twice the context, the aggregator has room to read 4 candidate write-ups and still reason at full length.

These runs can't separate the two changes, a stronger model and a longer context. The follow-up ablation ([REPORT_step3b_q35_32k_ablation.md](REPORT_step3b_q35_32k_ablation.md)) does: capped at 32k, Qwen3.5-9B's RSA gap is −2.8 [−7.6, +1.6], so the gain comes from the context.

## Caveats

- **Latency.** RSA's critical path is 123k tokens, against 38k for majority vote, whose samples all run at once. The gain is in tokens, not in wall-clock time.
- **Effect size.** It is +2.3 points from 93 problems, and the confidence interval only counts the problem-to-problem variation. A methodological point: with only 16 baseline samples, the vote estimate at k = 16 is one draw per problem. Our first pass with 16 samples showed +5.3, and doubling the baseline to 32 brought it down to +2.3. The team methods were built from the first 16 samples, which voted about 1 point worse than the 32-sample average, so the comparison is if anything conservative toward RSA.
- **Contamination.** AIME 2026 and HMMT Feb 2026 took place in February 2026, close to Qwen3.5's release. The partial-prompt probe (step 1) found no memorization on any 2024–2026 set for Qwen3.5-9B, and HMMT Nov 2025 shows the same gain. Contamination would also lift voting and RSA alike.
- **RSA was one of five methods tried on Qwen3-8B and one of three here.** It's the only one that clears the bar, and the hypothesis that RSA would work was formed before this run, from its per-sample gains on Qwen3-8B.

## Cost

| Item | Cost |
|---|---|
| Pilot | $1.7 |
| 32-sample baseline | $91 |
| Team methods | $124 |
| **Total for this step** | **about $216** |
| **Project to date** | **about $720 of the $1,800 cap** |

## Reproduce

```bash
uv run python -m pm.baseline --model Qwen/Qwen3.5-9B --benches hmmt_nov_2025,aime_2026,hmmt_feb_2026 --n 32
./run_methods_q35.sh
uv run python -m pm.analyze --tag q35_
```
