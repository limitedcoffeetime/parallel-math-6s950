# Step 4: Does training on short rewrites of its own solutions teach the model to think less?

**Why:** the PI's plan (Nov 6) is to gain capability with extra test-time compute, show the gain, and then distill it into one model that no longer needs the extra compute. This run tries the last step with thinking length as the cost: train Qwen3.5-9B on short rewrites of its own long, correct solutions and see whether it reaches the same answers in fewer tokens.

**Answer: no.** The student thinks 9× less (4.1k tokens per answer against 37.3k) but solves 14.2% of the 93 test problems where the base model solves 75.8%. A baseline that needs no training does better: cut the unchanged base model off at a token cap and make it answer (the forced answer from s1). That beats the student at every cap from 4k tokens up. The student is ahead only at 1k and 2k tokens, where nothing scores above 13%. Telling the base model to be brief changes nothing.

**Update, Nov 10:** a small pilot of the next step was run (train on the model's own samples that agree with RSA). Accuracy did not change: +0.9 points (−1.7 to +3.6) on all 93 problems, and −0.8 (−4.5 to +2.7) on the problems it was trained on. The student does think about 5% less. The numbers are under "What I would do next", option 1.

## Setup

- **Model and problems:** Qwen3.5-9B with a 64k context, the same 93 problems (HMMT Nov 2025, AIME 2026, HMMT Feb 2026), prompts, grading and sampling (temperature 1.0, top-p 0.95, top-k 20) as step 3. Everything ran on a lab Slurm cluster with vLLM 0.33.0, since the Tinker credits expired. The two backends agree: the base model scores 75.8% on vLLM (8 samples per problem) and 75.7% on Tinker (32 samples).
- **Teacher data** (`pm/short_data.py`): 869 past AIME problems (1983–2023, after s1-style quality and decontamination filters), each solved twice at 64k. For the 809 problems with a correct, finished solution of at most 48k tokens, the base model was shown the problem and its own solution and asked to rewrite it as the shortest complete line of reasoning. A rewrite was kept if its boxed answer equals the key, it is 150–12,000 tokens and at most 0.6× its source, and it does not mention the source. 744 were kept (92%). The median rewrite is 969 tokens, 5% of its source (median 21.0k). 728 went to training and 16 were held out.
- **Student** (`pm/train_lora.py`): LoRA of rank 32 on every projection layer, learning rate 1e-4, 3 epochs (546 steps, 13 minutes on one B200). The target is the rewrite as the thinking, then `</think>` and `Final Answer: $\boxed{…}$`. Held-out loss fell from 0.397 to 0.227 (0.207 after the first epoch). The adapter is merged into bf16 weights for serving, which leaves the loss at 0.227.
- **Test** (`pm/budget_eval.py`): 8 samples per problem at the full budget (64,268 tokens), each then scored at caps of 1k, 2k, 4k, 8k, 16k, 32k tokens and the full budget. Generation is autoregressive, so a full-budget sample cut at T tokens is exactly a sample drawn with a budget of T (the argument from step 3b). Two scoring rules:
  - **Runs until it stops:** a sample counts at cap C only if it finished within C tokens and is correct. A sample still thinking at C is wrong. This is how the Nov 4 students were rescored.
  - **Cut off and made to answer:** a sample still thinking at C has its thinking cut so the ending fits within C, `</think>` and `Final Answer: $\boxed{` are appended, and the model writes up to 128 tokens of answer. This is the forced answer of s1 (arXiv 2501.19393, §3.1).
- **"Be brief" baseline:** the base model with this added to the prompt: "Think as briefly as you can: take the most direct approach that works, carry out only the calculations the answer depends on, and do not explore alternatives or re-check steps you have finished."
- **Statistics:** accuracy is the mean over problems of the share of correct samples. Differences carry a 95% interval from a paired bootstrap over problems (`pm/budget_report.py`).

## Results

Accuracy at each token cap:

| Token cap | 1k | 2k | 4k | 8k | 16k | 32k | full (64k) |
|---|---|---|---|---|---|---|---|
| Base, runs until it stops | 0.0% | 0.0% | 0.0% | 0.8% | 8.5% | 45.3% | 75.8% |
| **Base, cut off at the cap and made to answer** | **1.2%** | **7.4%** | **22.6%** | **37.2%** | **52.6%** | **70.4%** | **78.6%** |
| Base told to be brief, runs until it stops | 0.0% | 0.0% | 0.0% | 1.5% | 12.2% | 47.6% | 75.8% |
| Base told to be brief, cut off and made to answer | 1.9% | 8.1% | 24.6% | 37.9% | 54.4% | 71.5% | 80.0% |
| **Student, runs until it stops** | **6.5%** | **12.0%** | **13.8%** | **14.2%** | **14.2%** | **14.2%** | **14.2%** |
| Student, cut off and made to answer | 8.2% | 12.2% | 14.0% | 14.4% | 14.4% | 14.4% | 14.4% |

Differences in points, with 95% intervals:

| | 1k | 2k | 4k | 8k | 16k | 32k | full (64k) |
|---|---|---|---|---|---|---|---|
| Student − base, both run until they stop | +6.5 [+3.5, +9.9] | +12.0 [+7.7, +16.8] | +13.8 [+9.3, +19.0] | +13.4 [+9.1, +18.1] | +5.8 [+2.4, +9.4] | −31.0 [−38.2, −24.2] | −61.6 [−68.5, −54.3] |
| **Student − base cut off and made to answer** | **+5.2 [+2.4, +8.6]** | **+4.6 [+0.9, +8.3]** | **−8.7 [−13.7, −4.3]** | **−23.0 [−29.3, −16.8]** | **−38.3 [−45.3, −31.6]** | **−56.2 [−63.2, −49.1]** | **−64.4 [−71.2, −57.3]** |
| Brief − base, both run until they stop | 0.0 | 0.0 | 0.0 | +0.7 [−0.1, +1.7] | +3.8 [+1.2, +6.6] | +2.3 [−0.3, +5.1] | 0.0 [−2.2, +2.2] |
| Brief − base, both cut off and made to answer | +0.7 [0.0, +1.6] | +0.7 [−1.5, +3.0] | +2.0 [−1.3, +5.5] | +0.7 [−1.9, +3.2] | +1.9 [−1.1, +5.2] | +1.1 [−1.3, +3.6] | +1.3 [−0.7, +3.4] |

How long the samples are:

| | 1k | 2k | 4k | 8k | 16k | 32k | full (64k) |
|---|---|---|---|---|---|---|---|
| Base: samples finished within the cap | 0.0% | 0.0% | 0.0% | 0.8% | 8.5% | 45.3% | 83.6% |
| Student: samples finished within the cap | 28.0% | 66.8% | 89.5% | 95.6% | 96.4% | 96.5% | 96.5% |
| Base: tokens used per sample | 1.0k | 2.0k | 4.1k | 8.2k | 16.1k | 28.0k | 37.3k |
| Base told to be brief: tokens used per sample | 1.0k | 2.0k | 4.1k | 8.2k | 15.9k | 27.3k | 36.9k |
| Student: tokens used per sample | 1.0k | 1.5k | 1.9k | 2.1k | 2.4k | 3.0k | 4.1k |

An ordinary sample is 37.3k tokens for the base model (median 34.4k), 36.9k when told to be brief (median 33.9k) and 4.1k for the student (median 1.5k).

Majority vote over k samples, at k times the mean sample's tokens:

| | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|
| Base | 75.8% at 37.3k | 79.8% at 74.6k | 83.2% at 149.3k | 83.3% at 298.5k |
| Student | 14.2% at 4.1k | 14.6% at 8.2k | 18.2% at 16.5k | 25.4% at 33.0k |

## What happened

1. **The student is short and wrong.** Its median answer is 1.5k tokens and it is right 14.2% of the time. On the 54 problems the base model solves in all 8 samples it scores 22.7%; on the other 39 it scores 2.6%. Read by hand, its answers are fluent one-pass solutions that skip the casework and the checking and assert lemmas that are false. The rewrites taught it what a clean solution looks like, not how to find one. The Nov 4 distillation students failed the same way (shorter, overconfident answers). 3.5% of its samples loop until the 64k limit.
2. **Cutting the base model off is a strong baseline that costs nothing.** At 8k tokens the base model has finished almost nothing (0.8%), but stopped there and made to answer it is right 37.2% of the time. Against that baseline the student is 8.7 points behind at 4k and 23.0 behind at 8k. It is ahead at 1k and 2k (+5.2 and +4.6 points, both significant), where it scores 6.5% and 12.0%. The crossover is between 2k and 4k tokens.
3. **Scoring unfinished samples as wrong flatters the student.** Under that rule it looks 13 to 14 points ahead at 4k and 8k (first difference row). The lead is over a model that has not been asked for its answer yet. Any claim that a model "thinks less" needs the forced-answer baseline next to it.
4. **Asking for brevity does almost nothing.** The instructed base model uses 36.9k tokens per answer against 37.3k. Made to answer at a cap, it is within 2 points of the uninstructed model everywhere, never significantly. Left to finish, it is 3.8 points ahead at 16k [+1.2, +6.6] and level at the full budget (75.8% for both).
5. **Voting does not buy the accuracy back.** Eight student samples and a majority vote reach 25.4% at 33.0k tokens. One base sample capped at 32k scores 45.3%, or 70.4% when made to answer.
6. **The waste is in when the base model stops, not in how it writes.** These numbers come from the forced answers already collected (`pm/budget_stop.py`, no GPU):
   - Of the base samples still thinking at a cap that go on to finish with the right answer, 48.2% already give it when cut off at 8k, 64.7% at 16k and 79.7% at 32k. Samples that end wrong or run out are right when cut off at most 3.3% of the time.
   - Once a cut-off sample gives the right answer, it almost always keeps it: 93.5% of those right at 4k are right at every later cap, 97.8% at 8k, 99.2% at 16k.
   - A stopping rule with the answer key (stop at the first cap where the forced answer is right) would score 79.6% at 26.3k tokens, against 75.8% at 37.3k for the ordinary run. The samples that are ever right hold the right answer by 18.0k tokens on average but run to 31.8k. This is an upper bound: no real rule has the key.
   - A rule without the key (ask for the answer at each cap from 4k up, stop when two in a row agree) scores 72.7% at 28.8k tokens: 23% fewer tokens for 5.9 points [3.9, 8.2] less than the 78.6% of answering at the full budget. Waiting for three in a row keeps the accuracy (78.2%) and saves almost nothing (35.3k). Knowing when the answer is settled is the hard part.
7. **One long sample beats several short ones and a vote at every budget.** Added Nov 10 from the samples already collected (`pm/budget_vote.py`, no GPU). Each option gets the same total token budget: one sample with all of it, or k samples with a k-th each. Every sample is cut off at its share and made to answer, and the most common answer is taken. A tie is split evenly, so a vote of two scores what one sample of that length does. Tokens actually used are in brackets (a sample that finishes early costs less).

   | Total budget | 8k | 16k | 32k | 64k |
   |---|---|---|---|---|
   | **One sample** | **37.2%** (8.1k) | **52.6%** (16.1k) | **70.4%** (28.0k) | **78.6%** (37.3k) |
   | 2 samples and a vote | 22.6% (8.1k) | 37.2% (16.3k) | 52.6% (32.1k) | 70.4% (56.0k) |
   | 4 samples and a vote | 10.1% (8.0k) | 26.8% (16.2k) | 41.8% (32.6k) | 58.1% (64.2k) |
   | 8 samples and a vote | 1.2% (7.7k) | 14.8% (16.0k) | 29.3% (32.5k) | 45.2% (65.2k) |
   | One sample − best split | +14.7 [+9.8, +19.8] | +15.3 [+11.4, +19.5] | +17.9 [+13.3, +22.8] | +8.2 [+5.5, +11.3] |

   - Matching on tokens actually used instead of the nominal budget widens the gap. One full-length sample (78.6% at 37.3k) is 26.1 points [20.2, 32.4] ahead of the best vote that costs no more (two samples cut at 16k: 52.6% at 32.1k).
   - A vote pays only on top of full-length samples. Four full-length samples and a vote score 82.6%, which is 4.0 points [+2.2, +5.9] above one sample at 4× the tokens. Eight score 83.3% (+4.7 [+1.7, +8.1] at 8×). With 8 samples per problem the vote of eight is a single draw per problem; step 3's 32-sample run put it at 85.3%.
   - Past one full sample the same holds. At 112k tokens, three full-length samples and a vote score 81.4% and four samples cut at 32k score 76.0% (−5.4 [−8.5, −2.7]). Eight samples cut at 32k and a vote (78.6% at 224k) only match one full-length sample, for six times its tokens.
   - The "be brief" arm gives the same picture (one sample leads the best split by 13.3, 16.5, 17.1 and 8.5 points).
   - The majority-vote table in Results follows step 3's convention: a sample that ran out of room is dropped from the vote instead of being made to answer. That is why it shows a vote of two at 79.8%.
   - So the gain worth distilling is what a vote or RSA adds on top of a full-length sample (step 3: RSA 89.8%, a vote at the same tokens 87.5%, both at about 774k tokens per problem). Short samples and a vote are not a cheaper teacher.

## What I would do next

This section is my suggestion. It does not come from the PI's papers, and the papers named in it are ones I looked up (IDs checked against arXiv on Nov 10). Revised Nov 10: the first version put early-exit distillation first. It is now second, because its ceiling is modest (below) and the capability gain was the part of the PI's plan that had not been tried on this model. Later on Nov 10 the pilot for option 1 was run. It showed no gain in accuracy (below).

**1. Distill the capability gain into a single sample.** This is step 3 of the PI's plan.

- **Teacher:** RSA (arXiv 2509.26626; 8 candidates, 4 per aggregation, 2 rounds) or a vote over full-length samples. Its answer is the label, so no answer key is needed.
- **Training data:** the model's own ordinary full-length samples whose final answer equals the label. Nothing is rewritten. Both failed students were trained on text written with information the student does not have at test time: the candidate solutions on Nov 4, the finished solution here. These samples were written with none.
- **Student:** the same LoRA recipe (`pm/train_lora.py`).
- **Test:** one sample at 64k on problems outside the training set, against the base model's 75.8%, with a paired bootstrap. The control is a student trained on the same number of its own samples chosen without the label.
- **Pilot, run Nov 10: no gain in accuracy** (`pm/split_half.py`, `pm/split_report.py`). The 93 test problems were split into two equally hard halves. The student was trained on 167 of the model's own samples from 42 problems of half A, labelled by RSA where its two runs agree. They agree on 42 of half A's 47 problems, and all 42 agreed answers turned out to be right, so every training sample is a correct solution. 79 of the 167 samples come from the 20 problems the base model sometimes misses. It was tested with 8 samples per problem at 64k on half A and on the 46 untouched problems of half B, against the base model measured the same way.

  | Problems | n | Base | Student | Difference (95% interval) | RSA |
  |---|---|---|---|---|---|
  | Half A, trained on | 47 | 78.5% | 77.7% | −0.8 (−4.5 to +2.7) | 90.4% |
  | Half A, only problems the base sometimes misses | 25 | 59.5% | 58.5% | −1.0 (−8.0 to +5.5) | 82.0% |
  | Half B, never seen | 46 | 73.1% | 75.8% | +2.7 (−1.4 to +6.8) | 89.1% |
  | Half B, only problems the base sometimes misses | 27 | 55.1% | 59.7% | +4.6 (−1.9 to +10.6) | 81.5% |
  | All | 93 | 75.8% | 76.7% | +0.9 (−1.7 to +3.6) | 89.8% |

  - **Accuracy did not move, even on the problems it was trained on.** Every interval includes zero, and no problem changed by half or more of its samples. Half B's +2.7 is what sampling noise looks like: with 8 samples the base scored 2 points under its 32-sample value on half B (75.1%) and 2 points over it on half A (76.5%).
  - **Training hardly changed the model.** 3 epochs, 126 steps, 15.4M tokens. Training loss went from 0.301 to 0.286. Loss on held-out correct samples went from 0.274 to 0.273 on half A and from 0.311 to 0.309 on half B. So the pilot cannot tell "these samples teach nothing" from "this dose is too small".
  - **Why nothing moved: the training data held almost nothing new.** The samples are the model's own, so the only thing in them that the model does not already produce is the choice of which samples were kept. 88 of the 167 come from the 22 problems the base model solves every time, where nothing was chosen. The other 79 come from 20 problems, and keeping only the correct ones carries 65 bits in total (the sum of −log2 of the share of samples kept; 0.39 bits per sample on average) across 5.1M completion tokens. RSA's gain sits where there is least to train on: 5.4 of the 6.6 problems it gains on half A come from the 8 problems the base model gets under half the time. Those gave 27 training samples (7 of the 8 problems), and on those 8 problems the student scores 35.9% against the base model's 35.9% (interval −14.1 to +14.1). s1's setting differs on exactly this point: its traces came from a stronger model (Gemini's thinking traces, trained into a Qwen2.5 model), so every trace held something the student did not produce.
  - **The student thinks slightly less.** This was not the planned test, so it is an observation. It uses 35.6k tokens per sample against 37.3k (−1.7k, −2.4k to −1.0k). It finishes within 32k tokens on 52.2% of samples against 45.3% (+6.9 points, +3.9 to +9.9), on both halves, with no loss of accuracy at the full budget. The cause is not known. A check on the cached results (Nov 10, later) ruled out the explanation first given here, that the student copied training samples that had all finished. The cut is largest where the training samples were ordinary: on the 36 problems both models always solve the student thinks 10.0% less (22.6k to 20.3k tokens, −2.3k, −2.9k to −1.6k; shorter on 31 of the 36), on the half it trained on (−9.0%) and on the half it never saw (−11.2%), and the training samples from such problems were as long as the base model's usual ones (22.1k against 21.9k). On the other 57 problems the cut is 2.8% (−1.3k, −2.4k to −0.3k) and the share cut off at 64k is unchanged (26.8% against 26.1%). All of the cut is in the thinking; the answer written after it is the same length. Two candidate causes, not separated. The samples from the 20 harder training problems were 12% shorter than the base model's average sample on those problems, because only correct, finished ones were kept, and the student may have picked that up as a general habit. Or fine-tuning on samples drawn with the top-p and top-k cut-offs makes the model more decisive whatever is selected. The same fine-tune on unselected samples would separate them. There is no control arm, so this cannot be credited to the RSA labels.
  - **Limits.** 46 held-out problems can only detect a change of about 7 points. One student, one seed, no control arm. The student was served from weights rounded to 16 bits, and the fine-tune is so small that the rounding error is 44.6% of the update's size. Its held-out loss still matches the unrounded student (0.2725 against 0.2727 on half A, 0.3089 against 0.3090 on half B). Serving 32-bit weights is not possible here: vLLM 0.33's kernel for this model on the B200 and B300 GPUs takes only 16-bit weights.
  - **Cost.** 2.65 GPU-hours: 1 h 0 min of training (preempted once and resumed), 1 h 35 min for the student test, and 3 min for a student test that failed at startup on the 32-bit weights.
- **Full version:** the same recipe on problems that are hard for this model and are not among the 93. Past AIME is too easy (82 of 869 pass a difficulty filter), so they would come from Polaris, screened with the model itself (`pm/screen.py`, 2 samples per problem) and labelled by RSA. It needs the PI's go-ahead. The pilot gives no sign that it would work. What the full version changes is the dose: 10 to 24 times the problems, all of them hard for the model.
  - **With the pool on disk:** 2,000 Polaris problems give about 440 hard ones, for about 25 to 40 GPU-hours (screen 6 to 11, RSA 12 to 20, training 5 to 8, test 1.6).
  - **At s1's size:** 1,000 hard problems need about 4,500 screened, for about 55 to 90 GPU-hours (screen 13 to 25, RSA 27 to 45, training 11 to 18, test 1.6). A control arm adds 10 to 20.
  - **Where the estimates come from (Nov 10, noon; nothing here has been run):** the expected pass rate of the 2-sample screen on the 30 Polaris pilot problems is 22.1% (16 samples each: 15 always solved, 10 sometimes, 5 never). RSA wrote 562k tokens per problem there, and a single sample 29.8k. Sampling ran at 21.0M tokens per GPU-hour on the past-AIME screen and 16.7M on the pilot's student test. Training ran at about 15M tokens per GPU-hour in the pilot (5.1M tokens, 3 passes, 1 h). An earlier version of this line said "about 1,000 problems, 20 GPU-hours or more" from the 2,000-problem pool. That was too low on cost and too high on yield.
- **Risks:** on Qwen3-8B, training on the model's own correct samples from mostly easy problems changed nothing (step 2b: −0.9 points [−3.0, +1.1]). The pilot on Qwen3.5-9B is the second such result (+0.9 points [−1.7, +3.6]). A gain has to come from hard problems, where the model is right only some of the time, and from much more training than either run had. RSA is also only 2.3 points [+0.4, +4.6] ahead of a plain vote at the same tokens, so a vote may be teacher enough.

**2. Early-exit distillation: cut the traces instead of rewriting them.** Finding 6 says the model often has the answer long before it stops. Take its own traces on past AIME, find by forced-answer probes the earliest point where the answer is right and stays right, cut the trace there, and fine-tune on the cut traces. The student keeps the model's own search and learns only where to stop. About 1 GPU-hour: probing, a 13-minute LoRA and one test run. It would be judged against the forced-answer baseline in the table.

- The ceiling is modest. The stopping rule with the answer key in finding 6 scores 79.6% at 26.3k tokens, against 78.6% at 37.3k for answering at the full budget: 30% fewer tokens at the same accuracy, and no real rule has the key. The rule without the key saves 23% and loses 5.9 points.
- The risk is the one seen twice already: the student learns to stop early without knowing it is right.
- Related work: DEER, "Dynamic Early Exit in Reasoning Models" (arXiv 2504.15895), exits at inference time when the model is confident; "Answer Convergence as a Signal for Early Stopping in Reasoning" (2506.02536); "Reasoning Models Know When They're Right" (2504.05419), which reads correctness from hidden states. None of the three fine-tunes on truncated traces as far as I have read; I have read their abstracts, not their full methods.

**3. Train with a reward for being right within a token budget,** as L1 (2503.04697, from the PI) does with RL on a length-conditioned reward. It is the largest of the three and needs an RL loop this project does not have. Not scoped.

**A question for the PI:** which matters more, higher first-try accuracy at the same thinking budget, or the same accuracy with less thinking? The two point to different experiments.

## Caveats

- One student, one seed, 93 problems, 8 samples per problem. The student's deficit is far outside the intervals; the small leads at 1k and 2k are not far outside them (lower bounds +2.4 and +0.9 points).
- **The Nov 4 low-budget result needs the same check.** Rescored by "runs until it stops", the Qwen3-8B SDFT student was 13.1 points ahead of its base at 8k tokens. No forced-answer baseline was run for Qwen3-8B, so that lead may also disappear, as the student's 13.4-point lead at 8k did here.
- The caps double each time, so the stopping-rule numbers in finding 6 are rough. A finer ladder would move them.
- The filter that drops rewrites mentioning their source fired on 40 clean rewrites (it matches "rewrite the equation"). That cost 5% of the training data. It should be fixed before the data is rebuilt, and it does not explain a 60-point gap.
- The rewriter was the base model itself, with a single prompt. A stronger rewriter or a different instruction was not tried, and I do not recommend trying: the failure is in what a rewrite can teach, not in its wording.

## Cost

| Item | GPU time (one GPU at a time, low-priority queue) |
|---|---|
| Teacher data (809 rewrites) | 23 min |
| Training | 20 min |
| Student test | 16 min |
| Base and "be brief" tests | 5 h 5 min |
| 1k and 2k caps for all three | 9 min |
| Failed and cancelled jobs | 1 min |
| **Total** | **about 6.2 GPU-hours** |

The past-AIME solutions the rewrites start from came from an earlier screen (2 h 12 min on Nov 9), not counted above.

The Nov 10 pilot (option 1 under "What I would do next") took another 2.65 GPU-hours on the same queue and is not in the table.

The base test took most of the time and most of the trouble. It was preempted three times and then timed out at 1 h 30 min on an A100, where the forced-answer requests ran far slower than on the B200/B300 nodes. A second "be brief" run was preempted once more. The sample cache kept every finished request, so no result was lost, only wall-clock time.

## Sources

- From the PI: s1 (arXiv 2501.19393), the forced answer and the data filters; Budget Guidance (2506.13752); L1 (2503.04697).
- Added by me: RSA, "Recursive Self-Aggregation Unlocks Deep Thinking in LLMs" (2509.26626), used in steps 1 and 3; "Self-Training Elicits Concise Reasoning" (2502.20122), the closest earlier work to this experiment (it reports about 30% fewer tokens on GSM8K and MATH, much easier problems); and the three early-exit papers above (2504.15895, 2506.02536, 2504.05419).

## Reproduce

On the cluster, from the project folder (one GPU per job; the cluster job scripts under `slurm/` are not part of this copy):

```bash
sbatch … slurm/pm_job.sh pm.short_data
sbatch … slurm/train_job.sh pm.train_lora --name short --data runs/short/train.jsonl --probe runs/short/probe.jsonl --epochs 3
PM_ADAPTER=short    sbatch … slurm/pm_job.sh pm.budget_eval --label short --caps 1024,2048,4096,8192,16384,32768
PM_SERVED=base_vllm sbatch … slurm/pm_job.sh pm.budget_eval --label base_vllm --brief --caps 1024,2048,4096,8192,16384,32768
PM_BACKEND=vllm uv run python -m pm.budget_report
PM_BACKEND=vllm uv run python -m pm.budget_stop base_vllm short
PM_BACKEND=vllm uv run python -m pm.budget_vote base_vllm base_vllm_brief
```

The pilot (Nov 10):

```bash
PM_BACKEND=vllm uv run python -m pm.split_half   # data/split_half.json, runs/split_half/{train,probe}.jsonl (no GPU)
sbatch … slurm/train_job.sh pm.train_lora --name split_a --data runs/split_half/train.jsonl --probe runs/split_half/probe.jsonl --epochs 3
PM_ADAPTER=split_a PM_DTYPE=bf16 sbatch … slurm/pm_job.sh pm.budget_eval --label split_a --caps 8192,16384,32768
uv run python -m pm.split_report                 # runs/split_report.json (no GPU)
```

The numbers are in `runs/budget_report.json` and `runs/budget_vote.json` (finding 7); the per-sample records are in `runs/budget_{base_vllm,base_vllm_brief,short}_{bench}.jsonl`.
