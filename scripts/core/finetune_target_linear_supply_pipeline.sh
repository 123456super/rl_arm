#!/usr/bin/env bash
# Continue the original 10M budget, then train a fresh 3M reversible gate.
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$task_root"
python_bin="${RL_PYTHON:-/home/c211/anaconda3/envs/rl/bin/python}"
export PYTHONPATH="$task_root/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
resume_checkpoint="${1:?Usage: $0 RESUME_CHECKPOINT [OUTPUT_DIR]}"
pipeline_dir="${2:-outputs/ppo/s2_target_linear_supply8_pipeline_$(date +%Y%m%d_%H%M%S)}"
mapfile -t resume_details < <("$python_bin" - "$resume_checkpoint" <<'PY'
import sys, torch
p = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
base = torch.load('outputs/base_models/s2_target_linear_structure_mix_rl_gate/scene_reference/motion_policy.pt',
                  map_location='cpu', weights_only=False)
target = int(base.get('global_step', base['step'])) + 10000000
step = int(p.get('global_step', p['step']))
if p['stage'] != 's1' or not int(base.get('global_step', base['step'])) <= step < target:
    raise SystemExit('Resume checkpoint must belong to the unfinished 10M Residual budget')
print(target)
print(target-step)
print(int((p.get('scene_prefetch') or {}).get('format') == 'target-reset-v1' or ((p.get('scene_prefetch') or {}).get('format') == 'target-reset-v2' and (p.get('scene_prefetch') or {}).get('block_size') == 16)))
print(int(step == int(base.get('global_step', base['step']))))
PY
)
test "${#resume_details[@]}" -eq 4
target_step="${resume_details[0]}"
remaining_steps="${resume_details[1]}"
reset_args=()
lr_args=()
if [[ "${resume_details[2]}" == 0 ]]; then
  reset_args+=(--reset-scene-prefetch)
fi
if [[ "${resume_details[3]}" == 1 ]]; then
  lr_args+=(--actor-lr 1e-5 --critic-lr 4e-5)
fi
mkdir -p "$(dirname -- "$pipeline_dir")"
mkdir "$pipeline_dir"
printf 'Remaining Residual steps: %s\nResidual log: %s/residual.log\n' "$remaining_steps" "$pipeline_dir"
"$python_bin" -u scripts/core/train_thesis_ppo.py \
  --config configs/experiments/paper_s2_target_linear_supply8_finetune10m.yaml \
  --stage s1 --resume "$resume_checkpoint" "${reset_args[@]}" \
  "${lr_args[@]}" \
  --steps "$remaining_steps" --num-envs 16 --rollout-length 256 --seed 12007 \
  --output-dir "$pipeline_dir" --run-name residual \
  > "$pipeline_dir/residual.log" 2>&1
residual_checkpoint="$pipeline_dir/residual/checkpoints/step_${target_step}.pt"
test -f "$residual_checkpoint"
"$python_bin" -u scripts/core/train_static_gate.py \
  --config configs/experiments/paper_s2_target_linear_supply8_gate3m.yaml \
  --checkpoint "$residual_checkpoint" --output "$pipeline_dir/gate" \
  --steps 3000000 --num-envs 16 --rollout-length 128 --seed 12007 \
  --scene-seed-start 181001 \
  --cpu-ids 0 6 12 18 1 7 13 19 2 8 14 20 3 9 15 21 \
  > "$pipeline_dir/gate.log" 2>&1
printf 'Completed pipeline: %s\n' "$pipeline_dir"
