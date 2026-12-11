#!/bin/zsh
# Wait for each distillation run's final sampler checkpoint, then evaluate it (16 samples, 93 main + AIME24).
source ~/.config/secrets/env
cd "$(dirname "$0")"
for n in rft sdft_answer sdft_team; do
  ( until grep -q "saved both" runs/$n.log 2>/dev/null; do sleep 60; done
    p=$(python3 -c "import json;print([json.loads(l) for l in open('runs/$n/checkpoints.jsonl')][-1]['sampler_path'])")
    echo "$n -> $p"
    uv run python -m pm.baseline --benches hmmt_nov_2025,aime_2026,hmmt_feb_2026,aime_2024 --n 16 --model_path "$p" --label $n > runs/eval_$n.log 2>&1
    echo "$n eval done" ) &
done
wait
