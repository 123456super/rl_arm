#!/usr/bin/env bash
# Archived Base+Residual -> additional 50M Residual -> 3M adapted RL gate.
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$task_root"
python_bin="${RL_PYTHON:-/home/c211/anaconda3/envs/rl/bin/python}"
export PYTHONPATH="$task_root/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
pipeline_dir="${1:-outputs/ppo/s2_target_linear_rebalance50m_pipeline_$(date +%Y%m%d_%H%M%S)}"
source_dir="outputs/base_models/s2_target_linear_structure_mix_rl_gate"
source_checkpoint="$source_dir/motion_policy.pt"
source_gate="$source_dir/rl_gate.pt"
source_step="$("$python_bin" - "$source_checkpoint" <<'PY'
import sys, torch
p = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
if p['stage'] != 's1':
    raise SystemExit('Expected the archived S1-architecture motion policy')
print(int(p.get('global_step', p.get('step', 0))))
PY
)"
test -f "$source_gate"
mkdir -p "$(dirname -- "$pipeline_dir")"
mkdir "$pipeline_dir"
mkdir "$pipeline_dir/initialization"
# Snapshot weights and resolved settings so subsequent baseline/config edits
# cannot silently change the later gate phase of this long-running pipeline.
"$python_bin" - "$source_dir" "$pipeline_dir" <<'PY'
import hashlib, json, shutil, sys
from pathlib import Path
from rl_risk_sac.utils.config import load_config
source, output = map(Path, sys.argv[1:])
weights = {}
for name in ('motion_policy.pt', 'rl_gate.pt'):
    destination = output / 'initialization' / name
    shutil.copy2(source / name, destination)
    weights[name] = dict(source=str(source / name),
                         sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
for name, config in (
    ('residual_config.json', 'paper_s2_target_linear_rebalance_finetune50m.yaml'),
    ('gate_config.json', 'paper_s2_target_linear_rebalance50m_gate3m.yaml'),
):
    (output / name).write_text(json.dumps(load_config(Path('configs/experiments') / config),
                                         ensure_ascii=False, indent=2)+'\n')
(output / 'initialization' / 'sources.json').write_text(json.dumps(weights, indent=2)+'\n')
PY
source_checkpoint="$pipeline_dir/initialization/motion_policy.pt"
source_gate="$pipeline_dir/initialization/rl_gate.pt"
residual_checkpoint="$pipeline_dir/residual/checkpoints/step_$((source_step + 50000000)).pt"
printf 'Pipeline: %s\nResidual target: %s\n' "$pipeline_dir" "$((source_step + 50000000))"
"$python_bin" -u scripts/core/train_thesis_ppo.py \
  --config "$pipeline_dir/residual_config.json" \
  --stage s1 --resume "$source_checkpoint" --reset-scene-prefetch \
  --steps 50000000 --num-envs 16 --rollout-length 256 --seed 12009 \
  --actor-lr 1e-5 --critic-lr 4e-5 \
  --output-dir "$pipeline_dir" --run-name residual \
  > "$pipeline_dir/residual.log" 2>&1
test -f "$residual_checkpoint"
"$python_bin" -u scripts/core/train_static_gate.py \
  --config "$pipeline_dir/gate_config.json" \
  --checkpoint "$residual_checkpoint" --initialize-from "$source_gate" \
  --output "$pipeline_dir/gate" --steps 3000000 \
  --num-envs 16 --rollout-length 128 --seed 12009 --scene-seed-start 281001 \
  --cpu-ids 0 6 12 18 1 7 13 19 2 8 14 20 3 9 15 21 \
  > "$pipeline_dir/gate.log" 2>&1
printf 'Completed pipeline: %s\n' "$pipeline_dir"
