#!/bin/zsh
# Launch every team method on each main benchmark as soon as its baseline file exists.
cd ~/projects/parallel-math && source ~/.config/secrets/env
for b in aime_2026 hmmt_feb_2026 hmmt_nov_2025; do
  (
    until [ -f runs/baseline_$b.jsonl ]; do sleep 60; done
    uv run python -m pm.methods agg --k 4 --benches $b > runs/m_agg4_$b.log 2>&1 &
    uv run python -m pm.methods agg --k 8 --benches $b > runs/m_agg8_$b.log 2>&1 &
    uv run python -m pm.methods debate --n 4 --benches $b > runs/m_debate4_$b.log 2>&1 &
    uv run python -m pm.methods rsa --n 8 --k 4 --t 2 --benches $b > runs/m_rsa_$b.log 2>&1 &
    uv run python -m pm.methods plan --k 4 --benches $b > runs/m_plan4_$b.log 2>&1 &
    wait
    echo "methods done $b"
  ) &
done
wait
echo "ALL METHODS DONE"
