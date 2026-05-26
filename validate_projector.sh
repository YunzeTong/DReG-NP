#!/bin/bash

TARGET_GPU=1
VISIBLE_DEVICE=$TARGET_GPU

# Configuration paths
PROMPTS_PATH="data/prompts/prompt_list.txt"
SAVE_PATH="results/validation"
LOGITS_PATH="data/scores/prob_scores"
PROJECTOR_PATH="checkpoints/final_projector/best.safetensors"
VAE_TAIL_PATH="checkpoints/final_projector/best_tail.safetensors"
PRELOAD_IMAGE_PATH="results/validation/images"

# Evaluation parameters
START_SEED=350
FINAL_SEED=400
EVAL_TOOLS=("Qwen" "BERTScore" "ImageReward")

# Generate and save images first
CUDA_VISIBLE_DEVICES=$VISIBLE_DEVICE python validate_projector.py \
    --multi_prompts_path "$PROMPTS_PATH" \
    --save_checkpoint_path "$SAVE_PATH" \
    --device "cuda" --torch_dtype bfloat16 \
    --validate_model_device "cuda" \
    --n_steps 50 \
    --start_val_seed $START_SEED --final_val_seed $FINAL_SEED \
    --height 1024 --width 1024 --batch_size 1 \
    --path2logits "$LOGITS_PATH" \
    --pretrain_projector_path "$PROJECTOR_PATH" \
    --VAE_tail_path "$VAE_TAIL_PATH" \
    --finetuned_model_arch "projector_with_VAE_tail" \
    --save_image \
    --eval_criterion "normal_test" --eval_tool_type "Qwen" --evaluate_original_image

# Run evaluation with each tool
for TOOL in "${EVAL_TOOLS[@]}"; do
    echo "Running evaluation with: $TOOL"

    CUDA_VISIBLE_DEVICES=$VISIBLE_DEVICE python validate_projector.py \
        --multi_prompts_path "$PROMPTS_PATH" \
        --save_checkpoint_path "$SAVE_PATH" \
        --device "cuda" --torch_dtype bfloat16 \
        --validate_model_device "cuda" \
        --n_steps 50 \
        --start_val_seed $START_SEED --final_val_seed $FINAL_SEED \
        --height 1024 --width 1024 --batch_size 1 \
        --path2logits "$LOGITS_PATH" \
        --pretrain_projector_path "$PROJECTOR_PATH" \
        --VAE_tail_path "$VAE_TAIL_PATH" \
        --finetuned_model_arch "projector_with_VAE_tail" \
        --preload_image_path "$PRELOAD_IMAGE_PATH" \
        --eval_criterion "normal_test" --eval_tool_type "$TOOL" --evaluate_original_image
done