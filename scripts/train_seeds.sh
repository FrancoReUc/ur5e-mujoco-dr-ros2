#!/usr/bin/env bash
# Train the Baseline vs DR seeds one after another (never in parallel).
# Baseline seed 0 is checkpoints/baseline_ppo. Run inside the ur5e_mujoco env.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 MUJOCO_GL=egl

mkdir -p outputs/runs
for spec in baseline:1 baseline:2 dr:0 dr:1 dr:2; do
    config=${spec%:*} seed=${spec#*:} run=${spec%:*}_s${spec#*:}
    busy=$(nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader)
    if [[ -n $busy ]]; then
        echo "GPU busy, not starting $run: $busy" >&2
        exit 1
    fi
    echo "=== $run start $(date -Is) (GPU free)"
    python -u scripts/train.py --config "configs/$config.yaml" --algo ppo \
        --timesteps 3000000 --seed "$seed" --run-name "$run" >"outputs/runs/$run.log" 2>&1
    for name in early mid best latest; do
        test -s "checkpoints/$run/$name.zip" && test -s "checkpoints/$run/${name}_vecnormalize.pkl"
    done
    tail -n 1 "outputs/runs/$run.log"
done
echo "ALL RUNS DONE $(date -Is)"
