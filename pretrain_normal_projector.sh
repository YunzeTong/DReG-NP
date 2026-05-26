CUDA_VISIBLE_DEVICES=2 python pretrain_normal_projector.py \
    --device "cuda" --torch_dtype bfloat16 \
    --n_steps 50 --epoch 50 \
    --start_training_seed 0 --final_training_seed 300 \
    --start_val_seed 300 --final_val_seed 320 --num_validation_interval 5 \
    --height 1024 --width 1024 --batch_size 8 --lr 0.0001 \
    --path2logits "data/scores/prob_scores" \
    --multi_prompts_path "data/prompts/prompt_list.txt" \
    --loss_type "VAE_tail" --lambda_loss 100 --compose_latent_with_random_noise \
    --save_checkpoint_path "checkpoints/pretrained_projector" 