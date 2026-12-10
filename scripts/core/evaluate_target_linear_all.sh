#!/usr/bin/env bash
# Five target layouts, each static and with one certified single-pass mover.
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$task_root"
python_bin="${RL_PYTHON:-/home/c211/anaconda3/envs/rl/bin/python}"
export PYTHONPATH="$task_root/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
episodes="${1:-1000}"
output_dir="${2:-outputs/evaluations/s2_target_linear_all_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}"
num_envs="${EVAL_NUM_ENVS:-8}"
read -r -a cpu_ids <<< "${EVAL_CPU_IDS:-0 6 12 18 1 7 13 19}"
[[ "$episodes" =~ ^[1-9][0-9]*$ && "$num_envs" =~ ^[1-9][0-9]*$ ]]
test "${#cpu_ids[@]}" -eq "$num_envs"
baseline="outputs/base_models/s2_target_linear_structure_mix_rl_gate"
motion="${EVAL_MOTION_CHECKPOINT:-$baseline/motion_policy.pt}"
gate="${EVAL_GATE_CHECKPOINT:-$baseline/rl_gate.pt}"
test -f "$motion"
test -f "$gate"
families=(clutter frame front_shelf top_box multi_shelf)
lqr_enabled="${EVAL_TERMINAL_LQR:-0}"
[[ "$lqr_enabled" == 0 || "$lqr_enabled" == 1 ]]
lqr_config="${EVAL_LQR_CONFIG:-configs/controllers/terminal_lqr.yaml}"
lqr_args=()
if [[ "$lqr_enabled" == 1 ]]; then
  test -f "$lqr_config"
  lqr_args=(--terminal-lqr-config "$lqr_config")
fi
if [[ "${EVAL_DRY_RUN:-0}" != 1 ]]; then
  mkdir -p "$(dirname -- "$output_dir")"
  mkdir "$output_dir"
  mkdir "$output_dir/configs"
  "$python_bin" - "$output_dir" "$motion" "$gate" "$episodes" "$lqr_enabled" "$lqr_config" <<'PY'
import json, sys, shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from rl_risk_sac.utils.config import load_config
out, motion, gate = map(Path, sys.argv[1:4])
families = ['clutter', 'frame', 'front_shelf', 'top_box', 'multi_shelf']
for family in families:
    config = load_config(f'configs/mainline/evaluation/{family}.yaml')
    assert config['thesis']['target_scenes']['families'][family] == 1.
    (out/'configs'/f'{family}.json').write_text(json.dumps(config, indent=2)+'\n')
if sys.argv[5] == '1':
    shutil.copy2(sys.argv[6], out/'configs/terminal_lqr.yaml')
(out/'manifest.json').write_text(json.dumps(dict(
    started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
    motion_checkpoint=str(motion.resolve()), gate_checkpoint=str(gate.resolve()),
    families=families, scenes=['static', 'hybrid'], episodes_per_group=int(sys.argv[4]),
    expected_groups=10, total_episodes=10*int(sys.argv[4]), seed_start=41001,
    deterministic=True, same_seed_range_in_every_group=True,
    terminal_lqr_enabled=sys.argv[5] == '1',
    terminal_lqr_config=str((out/'configs/terminal_lqr.yaml').resolve()) if sys.argv[5] == '1' else None,
    task_protocol_version=1,
    evaluation_group_configs={f'{scene}_{family}': str((out/'configs'/f'{family}.json').resolve())
                              for scene in ['static', 'hybrid'] for family in families},
    task_success_criterion=('first_safe_pose_then_lqr' if sys.argv[5] == '1'
                            else 'final_pose_hold_at_horizon'),
    dynamic_composition='static target layout plus exactly one certified blocking mover',
    obstacle_speed_m_s=.05, motion='one_way_linear', prediction_window_start_s=.2,
    diagnostics='full', physical_contacts='each physics substep',
    paired_geometry=False,
    pairing_note='Shared seeds do not imply identical static geometry across static/hybrid resets.'
), indent=2)+'\n')
PY
fi
if [[ "${EVAL_DRY_RUN:-0}" != 1 && "$lqr_enabled" == 1 ]]; then
  lqr_args=(--terminal-lqr-config "$output_dir/configs/terminal_lqr.yaml")
fi
failed=()
for scene in static hybrid; do
  for family in "${families[@]}"; do
    name="${scene}_${family}"
    config_path="$output_dir/configs/$family.json"
    if [[ "${EVAL_DRY_RUN:-0}" == 1 ]]; then
      config_path="configs/mainline/evaluation/$family.yaml"
    fi
    command=("$python_bin" -u scripts/core/evaluate_thesis_ppo.py
      --checkpoint "$motion" --rl-gate-checkpoint "$gate"
      --config "$config_path"
      --stage s1 --scene "$scene" --episodes "$episodes"
      --num-envs "$num_envs" --cpu-ids "${cpu_ids[@]}"
      --seed 41001 --device cpu "${lqr_args[@]}"
      --progress-every 100 --output "$output_dir/$name.json")
    if [[ "${EVAL_DRY_RUN:-0}" == 1 ]]; then
      printf '%q ' "${command[@]}"
      printf '\n'
      continue
    fi
    printf '\n[all-eval] Starting %s: %s episodes\n' "$name" "$episodes"
    if "${command[@]}" 2>&1 | tee "$output_dir/$name.log"; then
      printf '[all-eval] Finished %s\n' "$name"
    else
      failed+=("$name")
      printf '[all-eval] FAILED %s; completed episodes remain in its partial CSV\n' "$name" >&2
    fi
  done
done
if [[ "${EVAL_DRY_RUN:-0}" == 1 ]]; then exit 0; fi
"$python_bin" - "$output_dir" <<'PY'
import csv, json, sys
from pathlib import Path
out = Path(sys.argv[1])
manifest = json.loads((out/'manifest.json').read_text())
rows = []
for scene in manifest['scenes']:
    for family in manifest['families']:
        path = out/f'{scene}_{family}.json'
        row = dict(scene=scene, family=family, completed=path.exists())
        if path.exists():
            report = json.loads(path.read_text())
            row.update(episodes=report['episodes'],
                task_success=report['task']['success_rate'],
                task_success_criterion=report['task']['success_criterion'],
                lqr_precision_success=(report['terminal_lqr']['precision_success_rate']
                                       if report['terminal_lqr'] else None),
                collision=report['rates']['collision'],
                safe_final_5mm_005rad=report['rates']['safe_final_pose_5mm_0.05rad'],
                safe_final_10mm_01rad=report['rates']['safe_final_pose_10mm_0.1rad'],
                final_position_p95_m=report['metrics']['final_position_m']['percentiles']['95'],
                final_orientation_p95_rad=report['metrics']['final_orientation_rad']['percentiles']['95'],
                elapsed_s=report['elapsed_s'])
        rows.append(row)
fields = list(dict.fromkeys(key for row in rows for key in row))
with (out/'summary.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader(); writer.writerows(rows)
(out/'summary.json').write_text(json.dumps(rows, indent=2)+'\n')
print(f'[all-eval] Summary: {out / "summary.csv"}')
PY
if (( ${#failed[@]} )); then
  printf '[all-eval] Failed groups: %s\n' "${failed[*]}" >&2
  exit 1
fi
printf '[all-eval] All 10 groups completed: %s\n' "$output_dir"
