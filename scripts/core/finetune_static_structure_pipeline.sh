#!/usr/bin/env bash
# Sequential training: frozen Base + 10M Residual fine tuning, then a fresh 3M gate.
set -euo pipefail

task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$task_root"
python_bin="${RL_PYTHON:-/home/c211/anaconda3/envs/rl/bin/python}"
export PYTHONPATH="$task_root/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
pipeline_dir="${1:-outputs/ppo/s1_structure_mix_pipeline_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$(dirname -- "$pipeline_dir")"
mkdir "$pipeline_dir"
source_checkpoint="outputs/base_models/s2_target_linear_structure_mix_rl_gate/scene_reference/motion_policy.pt"
source_step="$("$python_bin" - "$source_checkpoint" <<'PY'
import sys, torch
p = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
print(int(p.get('global_step', p.get('step', 0))))
PY
)"
residual_checkpoint="$pipeline_dir/residual/checkpoints/step_$((source_step + 10000000)).pt"
printf 'Residual log: %s/residual.log\nGate log: %s/gate.log\n' "$pipeline_dir" "$pipeline_dir"

"$python_bin" -u scripts/core/train_thesis_ppo.py \
  --config configs/experiments/paper_s1_structure_mix_finetune10m.yaml \
  --stage s1 --resume "$source_checkpoint" --reset-scene-prefetch \
  --steps 10000000 --num-envs 16 --rollout-length 256 --seed 11001 \
  --actor-lr 1e-5 --critic-lr 4e-5 \
  --output-dir "$pipeline_dir" --run-name residual \
  > "$pipeline_dir/residual.log" 2>&1

test -f "$residual_checkpoint"
# Changed Residual means a changed policy contract. Train a fresh gate instead
# of resuming a selector bound to the original motion-policy hash.
"$python_bin" -u scripts/core/train_static_gate.py \
  --config configs/experiments/paper_s1_structure_mix_gate3m.yaml \
  --checkpoint "$residual_checkpoint" --output "$pipeline_dir/gate" \
  --steps 3000000 --num-envs 16 --rollout-length 128 --seed 11001 \
  --scene-seed-start 81001 \
  --cpu-ids 0 6 12 18 1 7 13 19 2 8 14 20 3 9 15 21 \
  > "$pipeline_dir/gate.log" 2>&1
printf 'Completed pipeline: %s\n' "$pipeline_dir"
