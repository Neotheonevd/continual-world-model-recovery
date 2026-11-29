#!/usr/bin/env bash
# Launch one uniquely named CW run from the project root.
set -euo pipefail

project="$PWD"
run_id="$1"
arm="$2"
shift 2
source "$project/src/cw_runtime.sh"

case "$arm" in
    finetuning) runner=cw_official.py ;;
    perfect-memory)
        runner=cw_official.py
        set -- --batch_size 512 --buffer_type reservoir --reset_buffer_on_task_change False "$@"
        ;;
    ewc)
        runner=cw_official.py
        set -- --cl_method ewc --cl_reg_coef 10000 "$@"
        ;;
    packnet)
        runner=cw_official.py
        set -- --cl_method packnet --packnet_retrain_steps 100000 --clipnorm 2e-05 "$@"
        ;;
    recall)
        runner=cw_official.py
        export CW_ENGINE=recall
        set -- --cl_method recall --batch_size 128 --behavior_cloning True --policy_reg_coef 10 \
            --use_multi_layer_head True --use_popArt True --agent_policy_exploration True \
            --carried_critic True --logger_output tsv "$@"
        ;;
    feedback-update|feedback-frozen|feedback-zero)
        runner=cw_feedback.py
        set -- --feedback-arm "${arm#feedback-}" --batch_size 512 --buffer_type reservoir \
            --reset_buffer_on_task_change False "$@"
        ;;
    *) echo "Unknown arm $arm" >&2; exit 2 ;;
esac

if [[ ! "$run_id" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
    echo "Invalid run identifier" >&2
    exit 2
fi

output="$project/runs/$run_id"
if [[ "${CW_RESUME:-0}" == "1" ]]; then
    [[ -f "$output/training-checkpoints/latest" && ! -f "$output/status.txt" ]]
else
    mkdir "$output"
fi
cd "$output"
exec 9>run.lock
flock -n 9
command=("$CW_ENV/bin/python" -u "$project/src/$runner" "$@")
segment=resources
invocation=invocation.txt
if [[ "${CW_RESUME:-0}" == "1" ]]; then
    stamp="$(date +%s%N)"
    segment="resume-resources-$stamp"
    invocation="resume-invocation-$stamp.txt"
fi
printf '%q ' "${command[@]}" > "$invocation"
printf '\n' >> "$invocation"

if [[ -x /usr/bin/time ]]; then
    /usr/bin/time -v -o "$segment.txt" "${command[@]}" >> console.log 2>&1
else
    { time "${command[@]}" >> console.log 2>&1; } 2> "$segment.txt"
fi
printf 'complete\n' > status.txt
