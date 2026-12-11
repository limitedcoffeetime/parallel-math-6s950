# Step 2a: ThreadWeaver replication, and does it beat majority vote?

**Setup:**
- Model: Qwen3-8B, LoRA rank 32, trained on Tinker.
- Data: ThreadWeaver's public stage-1 SFT set, 954 of the 959 trajectories. Five are over 32k tokens and were dropped.
- Training: 8 epochs, batch 16, 5% warmup then cosine. Learning rate 1e-4, which is the paper's 1e-5 full-fine-tune rate scaled 10× for LoRA.
- Loss: the paper's trie layout, rebuilt as equivalent causal-attention units. That is the full trajectory, plus one unit per later thread that sees only the shared prefix and the outlines.
- Decoding: a port of the paper's fork-join controller. It decodes until `</Outlines>`, runs one request per outline in parallel, joins the threads back into the context, and continues.
- Spend: about $208 in all ($142 training, $66 evaluation).

## Replication: matches the paper's stage-1 numbers

| AIME 2024, 16 samples/problem | Accuracy | Format correct | Tokens | Token latency |
|---|---|---|---|---|
| Paper, after stage-1 SFT (959 ex.) | 74.5% | 56.4% | — | — |
| Ours, epoch 4 | 75.0% | 44.8% | 18.9k | 16.0k |
| Ours, epoch 8 | 72.1% | 50.0% | 19.3k | 16.5k |
| Base Qwen3-8B (no fine-tune) | 74.8% | — | 15.3k | 15.3k |

"Format correct" means balanced `<Parallel>`, `<Outlines>` and `<Thread>` tags with at least 2 threads per block. Token latency is the critical path: sequential tokens plus the longest thread of each block.

Accuracy is within noise of the paper (±4 points at n = 30), and format correctness is somewhat lower. As the paper itself says, accuracy dips slightly after stage-1 SFT relative to base, and the format is only half learned at this stage. Its final numbers (79.9% on AIME24, 1.14× speedup) come after two further stages we did not run: self-training on 17k examples, then P-GRPO reinforcement learning.

## On the 93 post-release problems: no gain, slightly worse than voting

These are HMMT Nov 2025, AIME 2026 and HMMT Feb 2026, the same set as step 1. All results use 16 samples per problem.

| Model / decoding | Per-sample acc. | vs base [95% CI] | Tokens | Token latency | Self-parallelism | Hit 32k | Uses parallel blocks | Well-formed |
|---|---|---|---|---|---|---|---|---|
| Base Qwen3-8B | 54.4% | — | 18.0k | 18.0k | 1.00× | 14.7% | — | — |
| ThreadWeaver SFT, parallel decode | 52.5% | −1.9 [−4.2, +0.4] | 25.1k | 19.5k | 1.28× | 27.8% | 57% | 52% |
| Same model, ordinary decode | 52.8% | −1.7 [−3.4, 0.0] | 19.1k | 19.1k | 1.00× | 18.8% | 55% | 16% |

At equal generated tokens, ThreadWeaver majority vote is compared with base majority vote interpolated to the same tokens:

| Votes (TW, parallel decode) | TW maj@k | Base maj at equal tokens | Gap [95% CI] |
|---|---|---|---|
| 1 | 52.1% | 55.5% | **−3.4 [−6.0, −0.9]** |
| 4 | 60.7% | 63.8% | **−3.0 [−6.0, −0.0]** |
| 8 | 63.2% | 66.9% | −3.7 [−8.1, +0.6] |
| 16 | 64.7% | 69.1% | −4.4 [−11.8, +2.4] |

## What this shows

1. **Parallel decoding after SFT saves no time.** Threads do run in parallel (1.28× self-parallelism), but parallel decoding generates 31% more tokens than the same model decoding normally. Sibling threads can't see each other and repeat work, and the joined threads stay in the context. Its critical path (19.5k) ends up no shorter than ordinary decoding (19.1k) and is longer than the base model's (18.0k). The paper's latency gain comes from the RL stage, which rewards a shorter critical path directly.
2. **It hits the 32k context limit twice as often** (27.8% vs 14.7%). ThreadWeaver puts every thread back into the main context, so parallelism saves latency, not context. Under a 32k cap that costs accuracy on the hardest problems.
3. **Against voting at equal tokens it is 3–4 points worse,** and significantly so at 1 and 4 votes. Neither of the two math papers runs this comparison.
4. **On AIME 2024 the gap disappears:** −1.7 to +3.3 points, and every interval includes zero. On easy problems the context cap rarely binds. Paper-scale replication on AIME24 says little about harder problems.

Bottom line: ThreadWeaver's stage-1 SFT replicates, but it does not make Qwen3-8B better at hard math. At this stage its only possible advantage, lower latency, does not appear either. Running the paper's RL stage would cost an estimated $300–500 on Tinker. The paper reports equal accuracy after RL, with gains only in latency, so even that would not test the "team beats voting" hypothesis.

## Reproduce

```bash
uv run python -m pm.tw_data
uv run python -m pm.tw_train --epochs 8 --name tw_sft
uv run python -m pm.tw_infer --ckpt tinker://…/tw_sft-s0472 --label ep8 --benches aime_2024,aime_2026,hmmt_feb_2026,hmmt_nov_2025 --n 16 --mode parallel
uv run python -m pm.tw_infer --ckpt tinker://…/tw_sft-s0472 --label ep8 --benches aime_2024,aime_2026,hmmt_feb_2026,hmmt_nov_2025 --n 16 --mode sequential
uv run python -m pm.tw_analyze
```

The checkpoint paths are in `runs/tw_sft/checkpoints.jsonl`. The summary is in `runs/tw_summary.json`.
