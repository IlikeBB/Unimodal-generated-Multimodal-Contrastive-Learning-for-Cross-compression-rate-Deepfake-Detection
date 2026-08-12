#!/bin/bash
set -u

# Resume-only runner for the github_feedbackv2 OOM recovery pass.
# It keeps the original partial artifacts intact by writing to a new experiment name.

wait_for_screen_name="github_feedbackv2_train"
wait_for_previous_screen=false
fallback_gpu_id="4"
allow_fallback_gpu=false
idle_util_threshold=40
idle_memory_percent_threshold=40
gpu_wait_seconds=60
max_parallel_jobs=4
candidate_gpu_ids=()
blocked_gpu_ids=()
gpu_id_list=("$fallback_gpu_id")
max_parallel=1
job_index=0
failures=0
running_pids=()
running_gpus=()

train_dataset="VIPL"
finetune_dataset="FF++"
data_root="/ssd8/chihyu/Dataset/DeepFake_Dataset/FF++_landmark"
output_root="/ssd8/chihyu/Project/UMCL_Parallel/model_results/github_feedbackv2/runs"
log_root="/ssd8/chihyu/Project/UMCL_Parallel/model_results/github_feedbackv2/runs/logs"
record_root="/ssd8/chihyu/Project/UMCL_Parallel/model_results/github_feedbackv2/runs/run_records/resume_bs4"
clip_path="/ssd8/chihyu/Foundation_model/clip-vit-large-patch14"
seed=42
early_stop_monitor="val_auc"
early_stop_patience=10
early_stop_min_delta=0.0
early_stop_mode="max"

model_S=3
lr=0.001
comp_c40="c40"
comp_c23="c23"
comp_raw="raw"
bs=4
seq_len=160
EPOCH=100
exper_name="Demo_exper_init_1_bs4_resume"
loss_name="NegPerson"
warmup=true
text_prompt_weight=0.3
aff_alpha=0.5
aff_beta=0.3
phy_loss_w=0.1
CCTL_w=0.0
aff_loss_w=0.5
Mask_prob=0.0
Mask_percentage=0.5
text_prompt_filter=false
max_mask_count=0
classifier_module="mlp"

target_rates=("raw" "c40" "c40" "c40")
target_subsets=("DF" "DF" "FS" "F2F")

timestamp() {
    date "+%Y-%m-%d %H:%M:%S %Z"
}

wait_for_previous_training() {
    while screen -ls 2>/dev/null | grep -q "[.]${wait_for_screen_name}[[:space:]]"; do
        echo "[$(timestamp)] Waiting for existing screen ${wait_for_screen_name} to finish before c40/NT bs=4 recovery check."
        sleep 60
    done
}

maybe_add_c40_nt() {
    local metrics_file
    metrics_file="${output_root}/[c40]Demo_exper_init_1[Fix-Prompt_w=0.3][AffL-a_0.5_b0.3][WarmUp][phy_w0.1-CCTL_w0.0-AFF_w0.5][Mask_config-0.0_0.5_False_0][Classifier-mlp]/FF++/all/NT/metrics/validation_metrics.jsonl"
    if [[ -z "$metrics_file" ]]; then
        target_rates+=("c40")
        target_subsets+=("NT")
        return
    fi
    if [[ ! -f "$metrics_file" ]]; then
        target_rates+=("c40")
        target_subsets+=("NT")
        return
    fi

    python3 - "$metrics_file" <<'PY'
import json
import sys

path = sys.argv[1]
last = None
with open(path, "r", encoding="utf-8") as handle:
    for line in handle:
        line = line.strip()
        if line:
            last = json.loads(line)

complete = False
if last is not None:
    no_improve = int(last.get("epochs_without_improvement", -1))
    patience = int(last.get("early_stop_patience", 10))
    epoch = int(last.get("epoch", -1))
    complete = no_improve >= patience or epoch >= 99

sys.exit(0 if complete else 1)
PY
    if [[ $? -ne 0 ]]; then
        target_rates+=("c40")
        target_subsets+=("NT")
    fi
}

gpu_is_reserved() {
    local gpu_id="$1"
    local reserved_gpu
    for reserved_gpu in "${running_gpus[@]}"; do
        if [[ "$reserved_gpu" == "$gpu_id" ]]; then
            return 0
        fi
    done
    return 1
}

gpu_is_blocked() {
    local gpu_id="$1"
    local blocked_gpu
    for blocked_gpu in "${blocked_gpu_ids[@]}"; do
        if [[ "$blocked_gpu" == "$gpu_id" ]]; then
            return 0
        fi
    done
    return 1
}

previous_training_running() {
    screen -ls 2>/dev/null | grep -q "[.]${wait_for_screen_name}[[:space:]]"
}

pid_is_running() {
    local target_pid="$1"
    local live_pid
    for live_pid in $(jobs -pr); do
        if [[ "$live_pid" == "$target_pid" ]]; then
            return 0
        fi
    done
    return 1
}

refresh_running_jobs() {
    local new_pids=()
    local new_gpus=()
    local i pid gpu_id

    for i in "${!running_pids[@]}"; do
        pid="${running_pids[$i]}"
        gpu_id="${running_gpus[$i]}"
        if pid_is_running "$pid"; then
            new_pids+=("$pid")
            new_gpus+=("$gpu_id")
        else
            if ! wait "$pid"; then
                failures=$((failures + 1))
                echo "[$(timestamp)] Job pid=${pid} gpu=${gpu_id} finished with failure."
            else
                echo "[$(timestamp)] Job pid=${pid} gpu=${gpu_id} finished successfully."
            fi
        fi
    done

    running_pids=("${new_pids[@]}")
    running_gpus=("${new_gpus[@]}")
}

discover_blocked_training_gpus() {
    blocked_gpu_ids=()
    local current_user
    current_user="$(whoami)"

    local app_bus app_pid app_user app_cmd gpu_id gpu_bus
    while IFS=',' read -r app_bus app_pid _; do
        app_bus="${app_bus//[[:space:]]/}"
        app_pid="${app_pid//[[:space:]]/}"
        [[ "$app_pid" =~ ^[0-9]+$ ]] || continue

        app_user="$(ps -p "$app_pid" -o user= 2>/dev/null | awk '{print $1}')"
        app_cmd="$(ps -p "$app_pid" -o args= 2>/dev/null)"
        if [[ "$app_user" != "$current_user" || "$app_cmd" != *"train_main.py"* ]]; then
            continue
        fi

        while IFS=',' read -r gpu_id gpu_bus; do
            gpu_id="${gpu_id//[[:space:]]/}"
            gpu_bus="${gpu_bus//[[:space:]]/}"
            if [[ "$gpu_bus" == "$app_bus" && "$gpu_id" =~ ^[0-9]+$ ]]; then
                blocked_gpu_ids+=("$gpu_id")
            fi
        done < <(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader,nounits 2>/dev/null)
    done < <(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null)
}

discover_candidate_gpus() {
    candidate_gpu_ids=()
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        return
    fi
    discover_blocked_training_gpus

    while IFS=',' read -r gpu_id gpu_util memory_used memory_total; do
        gpu_id="${gpu_id//[[:space:]]/}"
        gpu_util="${gpu_util//[[:space:]]/}"
        memory_used="${memory_used//[[:space:]]/}"
        memory_total="${memory_total//[[:space:]]/}"

        if [[ "$gpu_id" =~ ^[0-9]+$ && "$gpu_util" =~ ^[0-9]+$ && "$memory_used" =~ ^[0-9]+$ && "$memory_total" =~ ^[0-9]+$ && "$memory_total" -gt 0 ]]; then
            local memory_percent=$((memory_used * 100 / memory_total))
            if (( gpu_util < idle_util_threshold && memory_percent < idle_memory_percent_threshold )) && ! gpu_is_blocked "$gpu_id"; then
                candidate_gpu_ids+=("$gpu_id")
            fi
        fi
    done < <(nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null)
}

configure_parallel() {
    max_parallel="$max_parallel_jobs"
    if (( max_parallel > ${#target_rates[@]} )); then
        max_parallel="${#target_rates[@]}"
    fi
    if (( max_parallel < 1 )); then
        max_parallel=1
    fi
}

acquire_gpu() {
    local gpu_id
    while true; do
        refresh_running_jobs
        discover_candidate_gpus

        for gpu_id in "${candidate_gpu_ids[@]}"; do
            if ! gpu_is_reserved "$gpu_id"; then
                echo "$gpu_id"
                return 0
            fi
        done

        if [[ "$allow_fallback_gpu" == "true" ]] && ! gpu_is_reserved "$fallback_gpu_id"; then
            echo "[$(timestamp)] No GPU below thresholds; fallback to gpu ${fallback_gpu_id}." >&2
            echo "$fallback_gpu_id"
            return 0
        fi

        echo "[$(timestamp)] No available GPU below thresholds. Waiting ${gpu_wait_seconds}s. Rule: utilization.gpu < ${idle_util_threshold}% and memory.used/memory.total < ${idle_memory_percent_threshold}%; reserved=${running_gpus[*]:-none}; blocked_existing_train=${blocked_gpu_ids[*]:-none}." >&2
        sleep "$gpu_wait_seconds"
    done
}

wait_for_slot() {
    while true; do
        refresh_running_jobs
        if (( ${#running_pids[@]} < max_parallel )); then
            return
        fi
        sleep 30
    done
}

wait_for_all_jobs() {
    while (( ${#running_pids[@]} > 0 )); do
        refresh_running_jobs
        sleep 30
    done
}

launch_train_job() {
    local train_rate_name="$1"
    local subset_name="$2"

    wait_for_slot
    local gpu_id
    gpu_id="$(acquire_gpu)"
    job_index=$((job_index + 1))

    echo "[$(timestamp)] [resume-bs4][job ${job_index}] loss=${loss_name} train_rate=${train_rate_name} subset=${subset_name} gpu=${gpu_id}"
    CUDA_VISIBLE_DEVICES="$gpu_id" python3 train_main.py \
        --exper_name="$exper_name" \
        --data_root="$data_root" \
        --output_root="$output_root" \
        --log_root="$log_root" \
        --clip_path="$clip_path" \
        --seed "$seed" \
        --train_dataset="$train_dataset" \
        --finetune_dataset="$finetune_dataset" \
        --subset="$subset_name" \
        --comp_1_loader="$comp_c23" \
        --comp_2_loader="$comp_c40" \
        --comp_3_loader="$comp_raw" \
        --model_S="$model_S" \
        --epoch "$EPOCH" \
        --bs "$bs" \
        --lr "$lr" \
        --seq_len "$seq_len" \
        --loss "$loss_name" \
        --continue_model \
        --early_stop_monitor="$early_stop_monitor" \
        --early_stop_patience "$early_stop_patience" \
        --early_stop_min_delta "$early_stop_min_delta" \
        --early_stop_mode="$early_stop_mode" \
        --train_rate="$train_rate_name" \
        --warmup="$warmup" \
        --Mask_prob="$Mask_prob" \
        --Mask_percentage="$Mask_percentage" \
        --text_prompt_filter="$text_prompt_filter" \
        --max_mask_count="$max_mask_count" \
        --text_prompt_weight="$text_prompt_weight" \
        --aff_alpha="$aff_alpha" \
        --aff_beta="$aff_beta" \
        --phy_loss_w="$phy_loss_w" \
        --CCTL_w="$CCTL_w" \
        --aff_loss_w="$aff_loss_w" \
        --classifier_module="$classifier_module" &

    local pid=$!
    running_pids+=("$pid")
    running_gpus+=("$gpu_id")
    echo "[$(timestamp)] [resume-bs4][job ${job_index}] pid=${pid} reserved_gpu=${gpu_id}"
}

mkdir -p "$record_root"
echo "[$(timestamp)] Resume bs=4 recovery starting."
echo "record_root: ${record_root}"
echo "exper_name: ${exper_name}"
echo "initial_targets: raw/DF c40/DF c40/FS c40/F2F"
if [[ "$wait_for_previous_screen" == "true" ]]; then
    wait_for_previous_training
fi
previous_training_was_running=false
if previous_training_running; then
    previous_training_was_running=true
    echo "[$(timestamp)] Existing screen ${wait_for_screen_name} is still running; c40/NT will not be duplicated while the original bs=4 job is active."
else
    maybe_add_c40_nt
fi
configure_parallel
echo "[$(timestamp)] Recovery jobs: ${#target_rates[@]}; max_parallel=${max_parallel}; gpu_rule=utilization.gpu<${idle_util_threshold}% and memory.percent<${idle_memory_percent_threshold}%"
for i in "${!target_rates[@]}"; do
    launch_train_job "${target_rates[$i]}" "${target_subsets[$i]}"
done

wait_for_all_jobs
if [[ "$previous_training_was_running" == "true" ]]; then
    wait_for_previous_training
    before_nt_check_count=${#target_rates[@]}
    maybe_add_c40_nt
    if (( ${#target_rates[@]} > before_nt_check_count )); then
        echo "[$(timestamp)] Original c40/NT did not complete; launching c40/NT bs=4 recovery."
        launch_train_job "c40" "NT"
        wait_for_all_jobs
    else
        echo "[$(timestamp)] Original c40/NT completed; no duplicate bs=4 recovery needed."
    fi
fi
if (( failures > 0 )); then
    echo "[$(timestamp)] Recovery training finished with ${failures} failed job(s)."
    exit 1
fi
echo "[$(timestamp)] Recovery training finished successfully."
