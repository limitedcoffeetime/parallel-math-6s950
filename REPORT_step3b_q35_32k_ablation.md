# Step 3b: Is RSA's gain from the model or from the 64k context?

**Why:** step 3 moved from Qwen3-8B at 32k to Qwen3.5-9B at 64k, and RSA went from no gain to +2.3 points over majority vote. That run changed two things at once. This ablation keeps Qwen3.5-9B and caps it at 32k.

**Answer: the context.** At a 32k cap, RSA on Qwen3.5-9B no longer beats voting: −2.8 points [95% CI −7.6, +1.6], against +2.3 [+0.4, +4.6] at 64k. That is the same null result as Qwen3-8B at 32k (+0.6 n.s.). With 32k, Qwen3.5-9B is also no stronger a solver than Qwen3-8B. The gain needs a budget long enough for the model to finish its reasoning.

## Setup

- **Model and problems:** Qwen3.5-9B, the same 93 problems, prompts, grading and sampling (temperature 1.0, top-p 0.95, top-k 20) as step 3.
- **Baseline, at no cost:** generation is autoregressive, so a 64k sample cut at T tokens has exactly the distribution of a sample drawn with a T-token budget. `pm/derive_cap.py` reloads the tokens of the 32 cached 64k samples per problem and cuts each at 31,500 tokens, the same budget rule as the Qwen3-8B baseline. It then decodes and regrades them. A check with no cut reproduces all 2,976 step-3 grades exactly.
- **RSA:** newly run with the same settings as step 3 (8 candidates, 4 per aggregation, 2 rounds, 2 runs per problem), on the cut candidates. Each aggregator call has a 32,768-token context.

## Results

| Qwen3.5-9B, 93 problems | 64k context | 32k cap |
|---|---|---|
| Single-sample accuracy | 75.6% | 43.1% |
| Samples that hit the cap | 18.8% | 57.0% |
| Majority vote, 16 / 32 samples | 86.9% / 88.2% | 66.6% / 71.0% |
| RSA, 1 round | 88.2% | 64.0% |
| **RSA, 2 rounds** | **89.8%** | **66.1%** |
| Vote at RSA's token budget | 87.5% | 68.9% |
| **RSA gap vs vote [95% CI]** | **+2.3 [+0.4, +4.6]** | **−2.8 [−7.6, +1.6]** |
| Gap on the hard subset | +9.0 (24 problems) | −4.9 (52 problems) |
| Aggregator calls that hit the cap | — | 46% |
| RSA round 0 → 1 → 2, group accuracy | 75.0 → 80.8 → 84.9% | 43.1 → 50.5 → 55.8% |
| RSA round 0 → 1 → 2, group majority | 84.4 → 88.2 → 89.8% | 60.8 → 64.0 → 66.1% |

For reference, Qwen3-8B at 32k: single sample 54.4%, maj@16 69.1%.

## What happened

1. **Qwen3.5-9B needs more than 32k for most of these problems.** At 64k its mean answer is 37.9k tokens. A 32k cap cuts off 57% of samples before they answer, and single-sample accuracy falls from 75.6% to 43.1%. That is below Qwen3-8B's 54.4% at the same cap. The model's advantage in step 3 came from reasoning longer, not from being better at equal length.
2. **RSA can't make up for the cut.** More than half its round-0 candidates have no write-up. The aggregator sees "(This solver ran out of space…)" for them, and 46% of the aggregator calls run out of space themselves. Recombination still lifts the group (43% → 56% per member), but voting over more independent samples climbs faster at the same budget.
3. **This removes the "stronger model" explanation.** On the same model, RSA beats voting only when the budget lets most solutions finish. Together with step 3, the evidence is that a team gain needs both an accurate candidate pool (most samples finish with an answer) and an aggregator with room to check several full write-ups.

## Caveats

- The cap hurts the candidates and the aggregator at once. This run can't say how much of RSA's gain needs a long aggregator and how much needs complete candidates. Running RSA with 64k candidates and a 32k aggregator would separate them.
- 93 problems; the 32k gap's CI is wide (−7.6 to +1.6). The finding is that the 64k gain disappears, not that RSA is significantly worse at 32k.

## Cost

| Item | Cost |
|---|---|
| 32k baseline (derived from cached samples) | $0 |
| RSA at 32k | $62 |
| **Project to date** | **about $782 of the $1,800 cap** |

## Reproduce

```bash
uv run python -m pm.derive_cap --model Qwen/Qwen3.5-9B --ctx 32768 --tag q35c32_
./run_rsa_q35c32.sh
uv run python -m pm.analyze --tag q35c32_
```
