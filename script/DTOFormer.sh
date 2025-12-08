#!/usr/bin/env bash
set -Eeuo pipefail

# Usage:
# - Single GPU (default):            bash train_test.sh
# - Single GPU choose GPU index:     GPU=1 bash train_test.sh
# - Two GPUs on a server (DP):       USE_MULTI_GPU=1 DEVICES="0,1" GPU=0 bash train_test.sh
#   PowerShell:
#     $env:USE_MULTI_GPU=1; $env:DEVICES="0,1"; $env:GPU=0; bash .\train_test.sh
# Notes:
# - Multi-GPU uses torch.nn.DataParallel over the GPUs listed in DEVICES.
# - Consider keeping CONCURRENCY=1 when USE_MULTI_GPU=1 to avoid OOM.

# Optional knobs (override via env): GPU, EPOCHS, ITR, SEQ_LEN, CONCURRENCY, USE_MULTI_GPU, DEVICES
GPU=${GPU:-0}
EPOCHS=${EPOCHS:-1}
ITR=${ITR:-1}
SEQ_LEN=${SEQ_LEN:-90}
CONCURRENCY=${CONCURRENCY:-1}
USE_MULTI_GPU=${USE_MULTI_GPU:-0}
DEVICES=${DEVICES:-"0,1"}

# Prediction horizons to sweep
PRED_LENS=(60 90 180 270)

run_one() {
    local dataset=$1
    local root=$2
    local data=$3
    local enc_in=$4
    local dec_in=$5
    local c_out=$6
    local ph1=$7
    local ph2=$8
    local radel_lambda=$9
    local pred_len=${10}

    local model_id="${dataset}_${SEQ_LEN}_${pred_len}"
    local extra_mgpu=()
    if [[ "${USE_MULTI_GPU}" -eq 1 ]]; then
        extra_mgpu=(--use_multi_gpu --devices "${DEVICES}")
    fi
    echo ">>> [${dataset}] pred_len=${pred_len} | GPU=${GPU} EPOCHS=${EPOCHS} ITR=${ITR}"
    time python -u run.py \
    --is_training 1 \
    --root_path "${root}" \
    --data_path "${data}" \
    --model_id "${model_id}" \
    --model DTOFormer \
    --data trace \
    --features M \
    --seq_len "${SEQ_LEN}" \
    --pred_len "${pred_len}" \
    --e_layers 2 \
    --d_layers 1 \
    --enc_in "${enc_in}" \
    --dec_in "${dec_in}" \
    --c_out "${c_out}" \
    --gpu "${GPU}" \
    "${extra_mgpu[@]}" \
    --des 'Exp' \
    --p_hidden_dims "${ph1}" "${ph2}" \
    --p_hidden_layers 2 \
    --use_RaDeL \
    --itr "${ITR}" \
    --RaDeL_lambda "${radel_lambda}" \
    --train_epochs "${EPOCHS}"
}

run_dataset() {
    local dataset=$1
    local root data enc dec cout ph1 ph2 lam
    case "${dataset}" in
        alibaba)
            root=./dataset/alibaba/
            data=alibaba_2018.csv
            enc=5; dec=5; cout=5
            ph1=256; ph2=256
            lam=0.3
            ;;
        bitbrain)
            root=./dataset/bitbrain/
            data=bitbrain.csv
            enc=6; dec=6; cout=6
            ph1=128; ph2=128
            lam=0.5
            ;;
        *)
            echo "Unknown dataset: ${dataset}" >&2; return 1;;
    esac

    local running=0
    for pl in "${PRED_LENS[@]}"; do
        if (( CONCURRENCY > 1 )); then
            run_one "${dataset}" "${root}" "${data}" "${enc}" "${dec}" "${cout}" "${ph1}" "${ph2}" "${lam}" "${pl}" &
            ((running++))
            if (( running >= CONCURRENCY )); then
                # Wait for any job to finish (bash 4.3+)
                wait -n || true
                ((running--))
            fi
        else
            run_one "${dataset}" "${root}" "${data}" "${enc}" "${dec}" "${cout}" "${ph1}" "${ph2}" "${lam}" "${pl}"
        fi
    done
    if (( CONCURRENCY > 1 )); then
        wait || true
    fi
}

main() {
    echo "GPU=${GPU} EPOCHS=${EPOCHS} ITR=${ITR} SEQ_LEN=${SEQ_LEN} CONCURRENCY=${CONCURRENCY} USE_MULTI_GPU=${USE_MULTI_GPU} DEVICES=${DEVICES}"
    run_dataset alibaba
    run_dataset bitbrain
}

main "$@"


