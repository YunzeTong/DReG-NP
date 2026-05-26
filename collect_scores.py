import os
import torch
import json
import argparse
from diffusers import StableDiffusionXLPipeline
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from utils.seed_dataset import GeneralSeedDataset, collate_fn
from utils.tool_utils import numpy_to_pil, pt_to_numpy, set_seed, resize_image
from utils.utils_with_computing_grad import generate_img_with_XL_no_grad
from judgement_with_scores.qwen_judgement import get_token_level_logits

def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Traverse seeds and record the evaluation score")
    
    # Configuration parameters
    parser.add_argument("--save_checkpoint_path", type=str, required=True)
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--n_steps", type=int, default=40)
    parser.add_argument("--global_seed", type=int, default=2025)

    parser.add_argument("--image_size_for_VLM", type=int, default=256)

    # data configuration
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--multi_prompts_path", type=str, default=None)
    parser.add_argument("--start_seed", type=int, default=0)
    parser.add_argument("--final_seed", type=int, default=100)

    parser.add_argument("--torch_dtype", type=str, required=True)
    parser.add_argument("--SD_pipeline_device", type=str, default="cuda")
    parser.add_argument("--validate_model_device", type=str, default="cuda")

    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()

    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    return args



def save_json_with_prob_logits(args, logits, single_token2score_map, actual_seed, comment):
    assert len(single_token2score_map) == logits.shape[0], f"{single_token2score_map}, {logits}"

    data_to_save = {}
    for i, key in enumerate(single_token2score_map.keys()):
        data_to_save[key] = logits[i].tolist()

    os.makedirs(f"{args.save_checkpoint_path}/prob_scores", exist_ok=True)
    with open(f"{args.save_checkpoint_path}/prob_scores/{actual_seed[0]}s_{comment}.json", "w", encoding="utf-8") as json_file:
        json.dump(data_to_save, json_file, ensure_ascii=False, indent=4)



def record_scores(args, ):
    torch.set_num_threads(2)

    set_seed(args.global_seed)

    torch_dtype = torch.float16
    if args.torch_dtype == "bfloat16":
        torch_dtype = torch.bfloat16
    elif args.torch_dtype == "float32":
        torch_dtype = torch.float32


    args.save_checkpoint_path += f"/seed_{args.start_seed}_{args.final_seed}"
    

    os.makedirs(f"{args.save_checkpoint_path}", exist_ok=True)
    f = open(f"{args.save_checkpoint_path}/record.txt", "w+")
    f.write(f"{args}\n")
    f.close()

    # SDXL configuration
    text_embed_dim = 2048
    base_channels = args.height // 8
    out_channels = args.height // 8

    # prepare SDXL pipeline
    image_generation_pipeline = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        use_safetensors=True,
        torch_dtype=torch_dtype
    )
    image_generation_pipeline.to(args.SD_pipeline_device)

    # Extract SDXL components
    text_encoder, text_encoder_2, tokenizer, tokenizer_2, unet, vae, ddim_scheduler = \
                    image_generation_pipeline.text_encoder,\
                    image_generation_pipeline.text_encoder_2,\
                    image_generation_pipeline.tokenizer,\
                    image_generation_pipeline.tokenizer_2,\
                    image_generation_pipeline.unet,\
                    image_generation_pipeline.vae,\
                    image_generation_pipeline.scheduler

    for name, module in image_generation_pipeline.components.items():
        if isinstance(module, torch.nn.Module):
            for param in module.parameters():
                param.requires_grad = False

    # 3. load VLM
    VLM_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        torch_dtype=torch_dtype
    ).to(args.validate_model_device)
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")


    # prepare data_loader, enumerate by seed sequence
    scoring_seeds = range(args.start_seed, args.final_seed)
    assert args.multi_prompts_path is not None
    prompts_list = []
    with open(args.multi_prompts_path, 'r', encoding='utf-8') as file:
        for line in file:
            stripped_line = line.strip()
            if stripped_line:
                prompts_list.append(stripped_line)
    
    scoring_dataset = GeneralSeedDataset(scoring_seeds, prompt_list=prompts_list, pipeline=image_generation_pipeline, 
                                device=args.SD_pipeline_device, h=args.height//8, w=args.width//8, torch_dtype=torch_dtype,
                                with_multi_prompts=True)
    data_loader = torch.utils.data.DataLoader(
        scoring_dataset,
        collate_fn=lambda examples: collate_fn(examples, with_multi_prompts=True),
        batch_size=1,
        num_workers=0,
    )

    for i, batch in enumerate(data_loader):

        original_latents, text_embed, prompt, actual_seed = batch["latents"].to(args.SD_pipeline_device), \
                                            batch["text_embed"].to(args.SD_pipeline_device), \
                                            batch["prompt"], \
                                            batch["seed_in_generator"]

        # Generate original image using SDXL
        original_img = generate_img_with_XL_no_grad(
            prompt, prompt_2=None, tokenizer=tokenizer, tokenizer_2=tokenizer_2, text_encoder=text_encoder,
            text_encoder_2=text_encoder_2, scheduler=ddim_scheduler, unet=unet, vae=vae, device=args.SD_pipeline_device,
            latents=original_latents.clone().detach(), height=args.height, width=args.width, num_inference_steps=args.n_steps
        )
        
        prompt_str = prompt[0]
        original_img = original_img.squeeze(0)

        original_postfix = f"{batch['text_embed_index'][0]}p_original"
        
        if original_img.shape[2] >= 512:
            os.makedirs(f"{args.save_checkpoint_path}/images", exist_ok=True)

            original_img = resize_image(original_img, args.image_size_for_VLM)
            original_img = original_img.to(torch_dtype)
            saved_image = numpy_to_pil(pt_to_numpy(original_img.clone().detach().unsqueeze(0)))[0]
            saved_image.save(f"{args.save_checkpoint_path}/images/{actual_seed[0]}s_{original_postfix}.png")

        logits_original_noise, single_token2score_map_original_noise = get_token_level_logits(
            original_img, prompt_str, processor, VLM_model, torch_dtype, max_new_tokens=128
        )

        # save discrete judgement
        os.makedirs(f"{args.save_checkpoint_path}/discrete_scores", exist_ok=True)

        with open(f"{args.save_checkpoint_path}/discrete_scores/{actual_seed[0]}s_{original_postfix}.json", "w", encoding="utf-8") as original_json:
            json.dump(single_token2score_map_original_noise, original_json, ensure_ascii=False, indent=4)

        save_json_with_prob_logits(args, logits_original_noise, single_token2score_map_original_noise, actual_seed, comment=original_postfix)



if __name__ == "__main__":
    args = parse_args()

    record_scores(args)