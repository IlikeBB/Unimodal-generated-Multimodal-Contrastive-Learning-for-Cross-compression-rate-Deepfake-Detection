#!/bin/bash
set -u

# Parallel execution controls. Edit these values in this file.
fallback_gpu_id="2"
allow_fallback_gpu=false
idle_memory_threshold_mb=5000
idle_util_threshold=10
max_parallel_jobs=4
idle_gpu_ids=()
gpu_id_list=("$fallback_gpu_id")
max_parallel=1

running_jobs=0
job_index=0
failures=0

discover_idle_gpus() {
    idle_gpu_ids=()
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        return
    fi

    while IFS=',' read -r gpu_id memory_used gpu_util; do
        gpu_id="${gpu_id//[[:space:]]/}"
        memory_used="${memory_used//[[:space:]]/}"
        gpu_util="${gpu_util//[[:space:]]/}"

        if [[ "$gpu_id" =~ ^[0-9]+$ && "$memory_used" =~ ^[0-9]+$ && "$gpu_util" =~ ^[0-9]+$ ]]; then
            if (( memory_used <= idle_memory_threshold_mb && gpu_util <= idle_util_threshold )); then
                idle_gpu_ids+=("$gpu_id")
            fi
        fi
    done < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null)
}

configure_parallel() {
    discover_idle_gpus

    if (( ${#idle_gpu_ids[@]} > 0 )); then
        gpu_id_list=("${idle_gpu_ids[@]}")
    elif [[ "$allow_fallback_gpu" == "true" ]]; then
        gpu_id_list=("$fallback_gpu_id")
        echo "No idle GPU found by nvidia-smi; fallback to gpu ${fallback_gpu_id}."
    else
        echo "No idle GPU found by nvidia-smi."
        echo "Idle rule: memory.used <= ${idle_memory_threshold_mb} MB and utilization.gpu <= ${idle_util_threshold}%."
        exit 1
    fi

    if (( total_jobs > 1 )); then
        max_parallel="$max_parallel_jobs"
        if (( max_parallel > ${#gpu_id_list[@]} )); then
            max_parallel="${#gpu_id_list[@]}"
        fi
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
    if (( ${#gpu_id_list[@]} < 1 )); then
        gpu_id_list=("$fallback_gpu_id")
    fi
}

wait_for_slot() {
    while (( running_jobs >= max_parallel )); do
        if ! wait -n; then
            failures=$((failures + 1))
        fi
        running_jobs=$((running_jobs - 1))
    done
}

wait_for_all_jobs() {
    while (( running_jobs > 0 )); do
        if ! wait -n; then
            failures=$((failures + 1))
        fi
        running_jobs=$((running_jobs - 1))
    done
}

launch_test_job() {
    local round="$1"
    local loss_name="$2"
    local test_subset="$3"
    local comp_name="$4"
    local cross_subset_name="$5"
    local epoch_count="$6"

    wait_for_slot
    local gpu_id="${gpu_id_list[$((job_index % ${#gpu_id_list[@]}))]}"
    job_index=$((job_index + 1))

    echo "[test][job ${job_index}] round=${round} loss=${loss_name} subset=${test_subset} comp=${comp_name} cross_subset=${cross_subset_name} gpu=${gpu_id}"
    CUDA_VISIBLE_DEVICES="$gpu_id" python3 test_alignment_all.py \
        --exper_name="$exper_name" \
        --train_dataset="$train_dataset" \
        --finetune_dataset="$finetune_dataset" \
        --test_dataset="$finetune_dataset" \
        --subset="$test_subset" \
        --comp_1_loader="$comp_c23" \
        --comp_3_loader="$comp_raw" \
        --comp_2_loader="$comp_c40" \
        --model_S="$model_S" \
        --epoch "$epoch_count" \
        --bs "$bs" \
        --seq_len "$seq_len" \
        --loss "$loss_name" \
        --test_comp="$comp_name" \
        --cross_subset="$cross_subset_name" \
        --Mask_prob="$Mask_prob" \
        --Mask_percentage="$Mask_percentage" \
        --text_prompt_filter="$text_prompt_filter" \
        --max_mask_count="$max_mask_count" \
        --text_prompt_weight="$text_prompt_weight" \
        --CCAL_alpha="$CCAL_alpha" \
        --CCAL_beta="$CCAL_beta" \
        --aff_alpha="$aff_alpha" \
        --aff_beta="$aff_beta" \
        --phy_loss_w="$phy_loss_w" \
        --CCTL_w="$CCTL_w" \
        --aff_loss_w="$aff_loss_w" \
        --classifier_module="$classifier_module" &

    running_jobs=$((running_jobs + 1))
}
train_dataset="VIPL"
EPOCH=1 # 20
epoch_val=0
model_S=3
lr=0.00001

# TODO
delta_T=10
numSample=4

comp_c40="c40"
comp_c23="c23"
comp_raw="raw"

bs=1
seq_len=160
MAX_ROUND=1
# FF++
finetune_dataset="FF++"
# exper_name="[c23][FF++]alignment_beta05[epoch30][rm_CCAL][lr1e-3][Fix-Prompt_w=0.3][AffL-a_0.5_b0.1][WarmUp][phy_w0.1-CCTL_w0.0-AFF_w0.5][Mask_config-0.0_0.5_False_0]"
all_test=("DF") #"DF" "F2F" "FS" "NT"
all_cross=("DF") #"DF" "F2F" "FS" "NT"
# comps=("raw" "c23" "c40") #  "c40" "raw"
comps=("c23") #  "c40" "raw"
# 消融實驗

exper_name="[c23]Demo_exper_init_1[Fix-Prompt_w=0.3][AffL-a_0.5_b0.3][WarmUp][phy_w0.1-CCTL_w0.0-AFF_w0.0][Mask_config-0.0_0.5_False_0][Classifier-mlp]"
# all_test=("all")
# all_cross=("all")

loss=("NegPerson") 
warmup=true
# ==========twin_dissim_sim_prompt_set==========
twin_dissim_sim_prompt_set=false
bce_alpha=0.7 #sim
bce_beta=0.3 #dissim
# ==========prompt weight==========
text_prompt_weight=0.5 #0.3
# ==========CCAL loss config==========
CCAL_alpha=0.5
CCAL_beta=0.5
# ==========affinity loss config==========
aff_alpha=0.5
aff_beta=0.5
# ==========Final loss config==========
phy_loss_w=0.1 #0.2
CCTL_w=0.5
aff_loss_w=0.5 #[Final Loss]
# ==========Mask Learning config==========
Mask_prob=0.0 #rPPG video, landmark遮罩機率
Mask_percentage=0.0 #text, rPPG video, landmark遮罩比例
text_prompt_filter=true #true = 完全使用無效Prompt
max_mask_count=0
# EPOCH=25
EPOCH=15 #Test total epoch + 2, 最後一個2是best epoch
classifier_module='mlp' #'mlp','trans_mlp'

total_jobs=$((MAX_ROUND * ${#loss[@]} * ${#all_test[@]} * ${#comps[@]} * ${#all_cross[@]}))
configure_parallel
echo "Test jobs: ${total_jobs}; max_parallel=${max_parallel}; gpu_ids=${gpu_id_list[*]}"
for round in $(seq 1 $MAX_ROUND)
do
    echo Round \#"$round"
    for loss in "${loss[@]}"; # MSE SmoothL1 L1 Cosine
    do  
        epoch=$EPOCH

        for test_all in "${all_test[@]}";
        do
            for comp in "${comps[@]}";
            do  
                for cross_subset in "${all_cross[@]}";
                do
                    launch_test_job "$round" "$loss" "$test_all" "$comp" "$cross_subset" "$epoch"
                done
            done
        done
    done
done

wait_for_all_jobs
if (( failures > 0 )); then
    echo "Testing finished with ${failures} failed job(s)."
    exit 1
fi
echo "Testing finished successfully."
