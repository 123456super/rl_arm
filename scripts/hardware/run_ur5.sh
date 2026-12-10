#!/usr/bin/env bash
set -euo pipefail
UR5_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
UR5_PYTHON="${UR5_PYTHON:-/home/c211/anaconda3/envs/rl/bin/python}"
UR5_RTDE_SITE="${UR5_RTDE_SITE:-/home/c211/.venvs/ur5/lib/python3.13/site-packages}"
if [[ ! -x "$UR5_PYTHON" ]]; then
    echo "UR5 Python interpreter not found: $UR5_PYTHON" >&2
    exit 2
fi
export PYTHONPATH="$UR5_REPO_ROOT/src:$UR5_RTDE_SITE${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$UR5_PYTHON" -u "$UR5_REPO_ROOT/scripts/hardware/control_ur5.py" "$@"
