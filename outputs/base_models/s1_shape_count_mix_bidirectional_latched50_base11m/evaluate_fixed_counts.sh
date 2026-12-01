#!/usr/bin/env bash
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "$package_dir/../../.." && pwd)"
output_dir="$project_root/outputs/evaluation/s1_shape_count_30m_baseline_fixed_counts_$(date +%Y%m%d_%H%M%S)"
for count in 1 2 3 4 5; do
  bash "$package_dir/evaluate.sh" \
    --config "$package_dir/configs/count_${count}.yaml" \
    --output "$output_dir/count_${count}_seed41001_1000.json" "$@"
done
