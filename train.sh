#!/bin/bash
set -u

# Parallel execution controls. Edit these values in this file.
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

timestamp() {
    date "+%Y-%m-%d %H:%M:%S %Z"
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
    if (( total_jobs > 1 )); then
        max_parallel="$max_parallel_jobs"
        if (( max_parallel > total_jobs )); then
            max_parallel="$total_jobs"
        fi
    else
        gpu_id_list=("${gpu_id_list[0]}")
        max_parallel=1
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
    local round="$1"
    local loss_name="$2"
    local train_rate_name="$3"
    local subset_name="$4"

    wait_for_slot
    local gpu_id
    gpu_id="$(acquire_gpu)"
    job_index=$((job_index + 1))

    echo "[$(timestamp)] [train][job ${job_index}] round=${round} loss=${loss_name} train_rate=${train_rate_name} subset=${subset_name} gpu=${gpu_id}"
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
    echo "[$(timestamp)] [train][job ${job_index}] pid=${pid} reserved_gpu=${gpu_id}"
}
train_dataset="VIPL"
finetune_dataset="FF++"
data_root="/ssd8/chihyu/Dataset/DeepFake_Dataset/FF++_landmark"
output_root="/ssd8/chihyu/Project/UMCL_Parallel/model_results/github_feedbackv2/runs"
log_root="/ssd8/chihyu/Project/UMCL_Parallel/model_results/github_feedbackv2/runs/logs"
clip_path="/ssd8/chihyu/Foundation_model/clip-vit-large-patch14"
seed=42
early_stop_monitor="val_auc"
early_stop_patience=10
early_stop_min_delta=0.0
early_stop_mode="max"

# EPOCH=20
epoch_val=0
model_S=3
lr=0.001

# TODO
delta_T=10 #時間間隔 或 時序相關特徵
numSample=4

comp_c40="c40"
comp_c23="c23"
comp_raw="raw"
train_rate="c23" #raw, c23, c40
bs=4
seq_len=160
MAX_ROUND=1

# FF++
exper_name="Demo_exper_init_1"
all=("DF" "NT" "FS" "F2F")

loss=("NegPerson") 
warmup=true
# ==========twin_dissim_sim_prompt_set==========
twin_dissim_sim_prompt_set=false  #是否啟用雙向Text Prompt進行混合訓練
bce_alpha=0.7            # sim 
bce_beta=0.3             # dissim
# ==========prompt weight==========
text_prompt_weight=0.3 #0.3
# ==========affinity loss config==========
aff_alpha=0.5 #0.5            # [Diagonal Loss] Affinity Loss Alpha Weight Rate 
aff_beta=0.3 #0.5             # [Cross-Modal Loss] Affinity Loss Beta Weight Rate 
# ==========Final loss config==========
phy_loss_w=0.1           # Physiological Loss Weight Rate
CCTL_w=0.0 #0.5               # Contrastive Compression Alignment Loss Weight Rate
aff_loss_w=0.5 #0.5           # Affinity Loss Weight Rate
# ==========Mask Learning config==========
Mask_prob=0.0            # rPPG video, landmark遮罩機率
Mask_percentage=0.5      # text, rPPG video, landmark遮罩比例
text_prompt_filter=false # [Train] true = 使用BMVC Eval Prompt; false = 使用Text Prompt Template
max_mask_count=0         # 最多遮幾個Input Data: 0 = 都不遮、1=遮rPPG或Land、2=遮rPPG和Land

test_all=("all")
EPOCH=100
classifier_module='mlp' #'mlp','trans_mlp'
# # script 
train_rates=("raw" "c23" "c40")
total_jobs=$((MAX_ROUND * ${#loss[@]} * ${#train_rates[@]} * ${#all[@]}))
configure_parallel
echo "Train jobs: ${total_jobs}; max_parallel=${max_parallel}; gpu_rule=utilization.gpu<${idle_util_threshold}% and memory.percent<${idle_memory_percent_threshold}%"
for round in $(seq 1 $MAX_ROUND)
do
    echo Round \#"$round"
    for loss in "${loss[@]}"; # MSE SmoothL1 L1 Cosine
    do  
        for train_rate in "${train_rates[@]}";
        do
            for subset in "${all[@]}";
            do  
                launch_train_job "$round" "$loss" "$train_rate" "$subset"
            done
        done
    done
done

wait_for_all_jobs
if (( failures > 0 )); then
    echo "Training finished with ${failures} failed job(s)."
    exit 1
fi
echo "Training finished successfully."
