python collect_scores.py \
    --multi_prompts_path "data/prompts/prompt_list.txt" \
    --save_checkpoint_path "data/scores" \
    --SD_pipeline_device cuda:1 --n_steps 50 --height 1024 --width 1024 \
    --validate_model_device cuda:1 --torch_dtype bfloat16 \
    --start_seed 0 --final_seed 350 \
    --image_size_for_VLM 256 