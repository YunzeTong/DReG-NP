

PROMPTS_LIST=(
    "p4"
)

# Training script execution
for ((i=0; i<${#PROMPTS_LIST[@]}; i++)); do
  
    PROMPT_IDX=${PROMPTS_LIST[i]}

    python train_projector_with_reward_model.py \
        --device "cuda:1" --torch_dtype bfloat16 \
        --validate_model_device "cuda:1" \
        --n_steps 50 --epoch 51 \
        --original_logits_from_preloading \
        --start_training_seed 0 --final_training_seed 50 \
        --start_val_seed 300 --final_val_seed 350 --num_validation_interval 5 \
        --height 1024 --width 1024 --batch_size 4 --lr 0.0001 \
        --loss_type "PPO" --sample_weight_type "concave" --max_sample_weight 5 \
        --save_checkpoint_path "checkpoints/final_projector" \
        --multi_prompts_path "data/prompts/prompt_list.txt" \
        --path2logits "data/scores/prob_scores" \
        --reward_model_path "checkpoints/reward_model/best.safetensors" \
        --pretrain_projector_path "checkpoints/pretrained_projector/best.safetensors" \
        --VAE_tail_path "checkpoints/pretrained_projector/best_tail.safetensors" \
        --lambda_constraint 300 --constraint_type "VAE_normalize" \
        --finetuned_model_arch "projector_with_VAE_tail" \
        --path2filtered_token "data/filtered_tokens.txt" \
        --clip_gradient --clip_max_grad_norm 1.0 --save_checkpoint
done