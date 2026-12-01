#!/usr/bin/env bash
# Zero-shot shape evaluation of the archived S1 model; no training is started.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$project_root"
episodes=1000
num_envs=16
seed=51001
groups="box,cylinder,sphere,capsule,mixed,ellipsoid,polyhedron"
package="outputs/base_models/s1_shape_generalization_bidirectional_latched50_base11m"
output_dir="outputs/evaluation/s1_shape_generalization_$(date +%Y%m%d_%H%M%S)"
while (($#)); do
  case "$1" in
    --episodes) episodes="${2:?missing episodes}"; shift 2 ;;
    --num-envs) num_envs="${2:?missing num-envs}"; shift 2 ;;
    --seed) seed="${2:?missing seed}"; shift 2 ;;
    --groups) groups="${2:?missing groups}"; shift 2 ;;
    --package) package="${2:?missing package}"; shift 2 ;;
    --output-dir) output_dir="${2:?missing output-dir}"; shift 2 ;;
    -h|--help)
      echo "Usage: bash $0 [--episodes 1000] [--num-envs 16] [--seed 51001] [--output-dir NEW_DIRECTORY] [--groups box,cylinder,sphere,capsule,mixed,ellipsoid,polyhedron] [--package BASELINE_DIRECTORY]"
      exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
for value in "$episodes" "$num_envs" "$seed"; do
  [[ "$value" =~ ^[0-9]+$ ]] || { echo "episodes/num-envs/seed must be integers" >&2; exit 2; }
done
((episodes > 0 && num_envs > 0)) || { echo "episodes/num-envs must be positive" >&2; exit 2; }
IFS=',' read -r -a shape_groups <<< "$groups"
((${#shape_groups[@]} > 0)) || { echo "empty shape groups" >&2; exit 2; }
for shape in "${shape_groups[@]}"; do
  case "$shape" in box|cylinder|sphere|capsule|mixed|ellipsoid|polyhedron) ;; *) echo "Unknown shape: $shape" >&2; exit 2 ;; esac
 done
[[ -f "$package/evaluate.sh" ]] || { echo "Missing baseline package: $package" >&2; exit 2; }
mkdir -p -- "$(dirname -- "$output_dir")"
mkdir -- "$output_dir"
output_dir="$(cd -- "$output_dir" && pwd)"
echo "Fixed five obstacles; original bidirectional_latched50 policy; ${episodes} episodes per group."
echo "Results: $output_dir"
for shape in "${shape_groups[@]}"; do
  echo "[$(date +%H:%M:%S)] Starting $shape; log: $output_dir/$shape.log"
  if ! bash "$package/evaluate.sh" \
      --static-obstacle-shape "$shape" --episodes "$episodes" \
      --num-envs "$num_envs" --seed "$seed" \
      --output "$output_dir/$shape.json" > "$output_dir/$shape.log" 2>&1; then
    tail -n 60 -- "$output_dir/$shape.log" >&2
    exit 1
  fi
  echo "[$(date +%H:%M:%S)] Finished $shape"
done
"${RL_PYTHON:-/home/c211/anaconda3/envs/rl/bin/python}" \
  scripts/core/summarize_shape_generalization.py "$output_dir" --groups "${shape_groups[@]}"
