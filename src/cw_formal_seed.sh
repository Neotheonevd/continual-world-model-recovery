#!/usr/bin/env bash
# From the project root, run one baseline or both paired feedback arms.
set -euo pipefail

seed="${1:?Specify the registered training seed}"
role="${2:?Specify perfect-memory or feedback}"
[[ "$seed" =~ ^[0-4]$ ]]
export CW_LEARNER=xla CW_UPDATE_BLOCK_SIZE=50 CW_CHECKPOINT_EVERY=20000
source src/cw_runtime.sh
mkdir -p spool runs
exec 8>"spool/CW10-formal-${role}-s${seed}.lock"
flock -n 8

args=(--tasks CW10 --seed "$seed" --steps_per_task 1000000 --replay_size 10000000
      --log_every 20000 --group_id cw10r)
prefix="CW10r-grouped"

run_arm() {
    local name="$1" arm="$2" resume=0
    [[ ! -f "runs/$name/status.txt" ]] || return 0
    if [[ -f "runs/$name/training-checkpoints/latest" ]]; then
        resume=1
    fi
    CW_RESUME="$resume" bash src/cw_run.sh "$name" "$arm" "${args[@]}"
}

case "$role" in
    perfect-memory)
        run_arm "$prefix-perfect-memory-s$seed" perfect-memory
        ;;
    feedback)
        shared="$prefix-feedback-prefix-s$seed"
        pointer="runs/$shared/training-checkpoints/latest"
        step=0
        if [[ -f "$pointer" ]]; then
            step="$(cut -d- -f1 "$pointer")"
        fi
        if (( step < 1000000 )); then
            status=0
            CW_STOP_AFTER=1000000 run_arm "$shared" feedback-update || status=$?
            if (( status != 75 )); then
                printf 'Shared prefix exited with status %s; expected checkpoint stop.\n' "$status" >&2
                exit 1
            fi
        fi
        [[ "$(cut -d- -f1 "$pointer")" == 1000000 ]]

        update="$prefix-feedback-update-s$seed"
        frozen="$prefix-feedback-frozen-s$seed"
        if [[ ! -d "runs/$update" ]]; then
            "$CW_ENV/bin/python" src/cw_fork.py "$shared" "$update" --core-step-scale 1
        fi
        if [[ ! -d "runs/$frozen" ]]; then
            "$CW_ENV/bin/python" src/cw_fork.py "$shared" "$frozen" --freeze-core
        fi
        run_arm "$update" feedback-update &
        update_pid=$!
        run_arm "$frozen" feedback-frozen &
        frozen_pid=$!
        status=0
        wait "$update_pid" || status=$?
        wait "$frozen_pid" || status=$?
        exit "$status"
        ;;
    *)
        printf 'Unknown formal role: %s\n' "$role" >&2
        exit 2
        ;;
esac
