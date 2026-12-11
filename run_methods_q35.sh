#!/bin/zsh
# Qwen3.5-9B (64k): the three team methods that came closest to voting on Qwen3-8B, per benchmark once its baseline exists.
cd ~/projects/parallel-math && source ~/.config/secrets/env
M=Qwen/Qwen3.5-9B
for b in aime_2026 hmmt_feb_2026 hmmt_nov_2025; do
  (
    until [ -f runs/baseline_q35_$b.jsonl ]; do sleep 60; done
    uv run python -m pm.methods agg --k 4 --benches $b --model $M > runs/q35_m_agg4_$b.log 2>&1 &
    uv run python -m pm.methods debate --n 4 --benches $b --model $M > runs/q35_m_debate4_$b.log 2>&1 &
    uv run python -m pm.methods rsa --n 8 --k 4 --t 2 --benches $b --model $M > runs/q35_m_rsa_$b.log 2>&1 &
    wait
    echo "methods done $b"
  ) &
done
wait
echo "ALL METHODS DONE"
