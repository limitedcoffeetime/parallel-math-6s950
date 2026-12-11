#!/bin/bash
# Qwen3.5-9B capped at 32k: RSA (n8 k4 t2) on the 32k-cut baseline (built by pm.derive_cap).
cd ~/projects/parallel-math && source ~/.config/secrets/env
for b in aime_2026 hmmt_feb_2026 hmmt_nov_2025; do
  uv run python -m pm.methods rsa --n 8 --k 4 --t 2 --benches $b --model Qwen/Qwen3.5-9B --ctx 32768 --tag q35c32_ > runs/q35c32_m_rsa_$b.log 2>&1 &
done
wait
echo "ALL DONE"
