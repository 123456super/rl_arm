#!/usr/bin/env bash
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "$package_dir/../../.." && pwd)"
cd "$project_root"
export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
exec env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "${RL_PYTHON:-/home/c211/anaconda3/envs/rl/bin/python}" -u \
  "$project_root/scripts/core/visualize_thesis_ppo.py" \
  --checkpoint "$package_dir/s1_baseline.pt" \
  --config "$package_dir/configs/count_5.yaml" \
  --use-checkpoint-base --stage s1 --scene static --device cuda:0 \
  --seed 41001 --residual-handoff-mode bidirectional_latched \
  --residual-cutoff-position-m 0.05 \
  --bidirectional-base-full-m 0.08 --bidirectional-base-risk-m 0.03 \
  --bidirectional-base-min-weight 0.25 --bidirectional-base-closing-full-m 0.005 \
  --clearance-residual-full-m 0.05 --clearance-residual-limited-m 0.08 \
  --clearance-residual-base-ratio 0.25 \
  --clearance-residual-goal-start-m 0.10 --clearance-residual-goal-full-m 0.075 \
  --playback-speed 0.5 --wait-on-exit "$@"
