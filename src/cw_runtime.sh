#!/usr/bin/env bash
# Source from the project root after installing archived upstream dependencies.
CW_ROOT="${CW_ROOT:-$PWD/bench/continual-world}"
CW_ENV="${CW_ENV:-$CW_ROOT/env-cpu}"
export CW_UPSTREAM="$CW_ROOT/upstream/continual_world-73f63bb4fa0b5d00bda973e20dfb783bfcf1b8aa"
export CW_RECALL_UPSTREAM="$CW_ROOT/upstream/RECALL-55770cc2d711353d78c8b476a32acf0298570d7c"
export MUJOCO_PY_MUJOCO_PATH="$CW_ROOT/upstream/mujoco200_linux"
export MUJOCO_PY_MJKEY_PATH="$CW_ROOT/upstream/mjkey.txt"
export MUJOCO_PY_FORCE_CPU=1
export LD_LIBRARY_PATH="$MUJOCO_PY_MUJOCO_PATH/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$CW_UPSTREAM:$CW_ROOT/upstream/Metaworld-0875192baaa91c43523708f55866d98eaf3facaf${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${CW_CUDA_SITE_PACKAGES:-}" ]]; then
    for library_dir in "$CW_CUDA_SITE_PACKAGES"/nvidia/*/lib "$CW_ENV"/lib/python*/site-packages/nvidia/*/lib; do
        if [[ -d "$library_dir" ]]; then
            export LD_LIBRARY_PATH="$library_dir:$LD_LIBRARY_PATH"
        fi
    done
fi
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"
export TF_FORCE_GPU_ALLOW_GROWTH=true
if [[ "${CW_LEARNER:-official}" == "xla" && -n "${CW_CHECKPOINT_EVERY:-}" ]]; then
    if [[ -z "${XLA_FLAGS:-}" ]]; then
        export XLA_FLAGS='--xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true'
    fi
    export TF_DETERMINISTIC_OPS="${TF_DETERMINISTIC_OPS:-1}"
fi
export TF_NUM_INTRAOP_THREADS="${TF_NUM_INTRAOP_THREADS:-2}"
export TF_NUM_INTEROP_THREADS="${TF_NUM_INTEROP_THREADS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
