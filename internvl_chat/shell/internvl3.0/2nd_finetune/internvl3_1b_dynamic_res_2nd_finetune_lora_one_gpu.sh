set -x

GPUS=${GPUS:-1}
BATCH_SIZE=${BATCH_SIZE:-64}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-4}
GRADIENT_ACC=$((BATCH_SIZE / PER_DEVICE_BATCH_SIZE / GPUS))

#SEED=${SEED:-$(date +%s)}

export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export MASTER_PORT=34229
export TF_CPP_MIN_LOG_LEVEL=3
export LAUNCHER=pytorch

export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1
export TORCH_NCCL_BLOCKING_WAIT=1

OUTPUT_DIR='./work_dirs/internvl_chat_v3/internvl3_1b_dynamic_res_2nd_finetune_lora'

if [ ! -d "$OUTPUT_DIR" ]; then
  mkdir -p "$OUTPUT_DIR"
fi


unset MASTER_ADDR MASTER_PORT RANK LOCAL_RANK WORLD_SIZE

export MASTER_ADDR=localhost
export MASTER_PORT=34229
export RANK=0
export LOCAL_RANK=0
export WORLD_SIZE=1

#RUN_EVAL_ONLY=1 CUDA_VISIBLE_DEVICES=0 \
CUDA_VISIBLE_DEVICES=0 \
python -m debugpy --listen 5678 --wait-for-client internvl/train/internvl_chat_finetune.py \
  --ddp_backend 'gloo' \
  --model_name_or_path "../pretrained/InternVL3-1B" \
  --conv_style "internvl2_5" \
  --use_fast_tokenizer False \
  --output_dir ${OUTPUT_DIR} \
  --train_meta_path "./shell/data/ai2d.json" \
  --validate_meta_path "./shell/data/ai2d_test.json" \
  --overwrite_output_dir True \
  --force_image_size 448 \
  --max_dynamic_patch 7 \
  --down_sample_ratio 0.5 \
  --drop_path_rate 0.0 \
  --freeze_llm False \
  --freeze_mlp True \
  --freeze_backbone True \
  --vision_select_layer -1 \
  --dataloader_num_workers 4 \
  --bf16 True \
  --num_train_epochs 1 \
  --per_device_train_batch_size ${PER_DEVICE_BATCH_SIZE} \
  --gradient_accumulation_steps ${GRADIENT_ACC} \
  --evaluation_strategy "steps" \
  --eval_steps 20 \
  --load_best_model_at_end True \
  --metric_for_best_model accuracy \
  --greater_is_better True \
  --save_strategy "steps" \
  --save_steps 20 \
  --save_total_limit 1 \
  --learning_rate 5e-5 \
  --weight_decay 0.01 \
  --warmup_ratio 0.03 \
  --lr_scheduler_type "cosine" \
  --logging_steps 1 \
  --max_seq_length 16384 \
  --do_train True \
  --do_eval True \
  --grad_checkpoint True \
  --group_by_length True \
  --dynamic_image_size True \
  --use_thumbnail True \
  --ps_version 'v2' \
  --report_to "wandb" \
  --use_backbone_lora 8 \
  --use_llm_lora 8 \
  --max_grad_norm 10.0 \
  2>&1 | tee -a "${OUTPUT_DIR}/training_log.txt"