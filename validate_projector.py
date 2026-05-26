import os
import torch
import argparse
from diffusers import StableDiffusionXLPipeline
from safetensors.torch import load_file
from torchvision import transforms
import time

from models.NoiseProjector import NoiseProjector
from models.VAE import VAE_tail

from utils.seed_logits_dataset import SeedDataset_MultiPrompts, only_prompt_collate_fn
from utils.tool_utils import set_seed
from utils.utils_with_computing_grad import generate_img_with_XL_no_grad


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Test Noise Projector")
    
    parser.add_argument("--save_checkpoint_path", type=str, required=True)
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--n_steps", type=int, default=40)
    parser.add_argument("--global_seed", type=int, default=2025)

    # training configuration
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--pretrain_projector_path", type=str, default=None)
    parser.add_argument("--VAE_tail_path", type=str, default=None)
    parser.add_argument("--finetuned_model_arch", type=str, default=None)
    parser.add_argument("--compose_latent_with_random_noise", action="store_true")

    # data configuration
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--multi_prompts_path", type=str, default=None)
    parser.add_argument("--start_val_seed", type=int)
    parser.add_argument("--final_val_seed", type=int, default=15)
    parser.add_argument("--image_size_for_VLM", type=int, default=256)

    # 
    parser.add_argument("--path2logits", type=str)

    parser.add_argument("--save_image", action="store_true")
    parser.add_argument("--preload_image_path", type=str, default=None)
    parser.add_argument("--evaluate_original_image", action="store_true")

    parser.add_argument("--torch_dtype", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--validate_model_device", type=str, default="cuda")

    # evaluate criterion
    parser.add_argument("--eval_criterion", type=str, required=True, default=None)
    parser.add_argument("--eval_tool_type", type=str, default=None)

    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()

    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    return args

def normal_test(args):
    from eval_metrics import ImageRewardEvaluator, QwenEvaluator, BERTScoreEvaluator

    start_time = time.time()

    torch.set_num_threads(2)

    set_seed(args.global_seed)

    torch_dtype = torch.float16
    if args.torch_dtype == "bfloat16":
        torch_dtype = torch.bfloat16
    elif args.torch_dtype == "float32":
        torch_dtype = torch.float32

    model_checkpoint_description = args.pretrain_projector_path.split("/")[-3]
    model_epoch_description = args.pretrain_projector_path.split("/")[-1].replace(".safetensors", "")
    model_description = f"{args.finetuned_model_arch}_{model_checkpoint_description}_{model_epoch_description}"
    args.save_checkpoint_path += f"/{args.eval_tool_type}/{args.start_val_seed}_{args.final_val_seed}/{model_description}"
    os.makedirs(f"{args.save_checkpoint_path}", exist_ok=True)
    f = open(f"{args.save_checkpoint_path}/record_{args.eval_criterion}_{args.eval_tool_type}_{'save' if args.save_image else ''}.txt", "w+")
    f.write(f"{args}\n")

    # SDXL configuration
    text_embed_dim = 2048
    base_channels = args.height // 8
    out_channels = args.height // 8

    # load model
    # 1. load our noise projector
    noise_projector = NoiseProjector(h=args.height//8, w=args.width//8, 
                                     base_channels=base_channels, out_channels=out_channels, 
                                     text_embed_dim=text_embed_dim
                                    ).to(args.device, dtype=torch_dtype)
    if args.pretrain_projector_path is not None:
        print(f"Load pretrained projector from existed path: {args.pretrain_projector_path}")
        f.write(f"Load pretrained projector from existed path: {args.pretrain_projector_path}\n")
        noise_projector.load_state_dict(load_file(args.pretrain_projector_path))
    else:
        print("Not load initialized noise projector")
        f.write("Not load initialized noise projector\n")

    if args.finetuned_model_arch == "projector_with_VAE_tail":
        VAE_normalizer = VAE_tail().to(args.device, dtype=torch_dtype)
        if args.VAE_tail_path is not None:
            VAE_normalizer.load_state_dict(load_file(args.VAE_tail_path))
            print(f"Load VAE tail from: {args.VAE_tail_path}")
            f.write(f"Load VAE tail from: {args.VAE_tail_path}\n")
        else:
            print("train VAE tail from scratch")
            f.write("Not load VAE tail, train from scratch")

    # 2. load SDXL pipeline for preparing text embedding and further image sampling
    image_generation_pipeline = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        use_safetensors=True,
        torch_dtype=torch_dtype
    ) 
    
    image_generation_pipeline.to(args.device)

    for name, module in image_generation_pipeline.components.items():
        if isinstance(module, torch.nn.Module):
            for param in module.parameters():
                param.requires_grad = False

    # prepare evaluation tool
    evaluation_model = None
    if args.eval_tool_type == "ImageReward":
        evaluation_model = ImageRewardEvaluator(args.device)
    elif args.eval_tool_type == "Qwen":
        evaluation_model = QwenEvaluator(device=args.device, torch_dtype=torch_dtype)
    elif args.eval_tool_type == "BERTScore":
        evaluation_model = BERTScoreEvaluator(device=args.device, torch_dtype=torch_dtype, 
                                            path2description=f"{args.save_checkpoint_path}/description")

    # prepare input, specify seed
    assert args.multi_prompts_path is not None
    prompts_list = []
    with open(args.multi_prompts_path, 'r', encoding='utf-8') as file:
        for line in file:
            stripped_line = line.strip()
            if stripped_line:
                prompts_list.append(stripped_line)


    val_seeds = range(args.start_val_seed, args.final_val_seed)
    val_dataset = SeedDataset_MultiPrompts(args.path2logits, val_seeds, prompt_list=prompts_list, 
                                            pipeline=image_generation_pipeline, device=args.device, 
                                            h=args.height//8, w=args.width//8, torch_dtype=torch_dtype,
                                            shuffle=False)
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        collate_fn=lambda examples: only_prompt_collate_fn(examples),
        batch_size=args.batch_size,
        num_workers=0,
    )

    to_pil = transforms.ToPILImage()
    noise_projector.eval()

    
    # validation process
    dir = f"{args.save_checkpoint_path}/val"
    if args.save_image:
        os.makedirs(dir, exist_ok=True)
    
    original_score_list, refined_score_list = [], []
    for val_i, val_batch in enumerate(val_loader):

        latents, text_embed = val_batch["latents"].to(args.device), val_batch["text_embed"].to(args.device)
        seeds_in_this_val_turn = val_batch["seed_in_generator"][0]
        prompt = val_batch["prompt"]
        val_prompt_idx = prompts_list.index(prompt[0])

        if args.save_image:
            if os.path.exists(f'{dir}/{seeds_in_this_val_turn}s_{val_prompt_idx}p_original.png'):
                continue
            refined_latents = noise_projector(latents, text_embed)

            if args.finetuned_model_arch == "projector_with_VAE_tail":
                mu, std, logvar = VAE_normalizer(refined_latents)
                if args.compose_latent_with_random_noise:
                    refined_latents = mu + std * torch.randn_like(latents)
                else:
                    refined_latents = mu + std * latents

            if args.evaluate_original_image:
                original_image = generate_img_with_XL_no_grad(
                    prompt, prompt_2=None, tokenizer=image_generation_pipeline.tokenizer, 
                    tokenizer_2=image_generation_pipeline.tokenizer_2, 
                    text_encoder=image_generation_pipeline.text_encoder,
                    text_encoder_2=image_generation_pipeline.text_encoder_2, 
                    scheduler=image_generation_pipeline.scheduler, unet=image_generation_pipeline.unet, vae=image_generation_pipeline.vae, device=args.device,
                    latents=latents.clone().detach(), height=args.height, width=args.width, num_inference_steps=args.n_steps
                )

            refined_image = generate_img_with_XL_no_grad(
                prompt, prompt_2=None, tokenizer=image_generation_pipeline.tokenizer, 
                tokenizer_2=image_generation_pipeline.tokenizer_2, 
                text_encoder=image_generation_pipeline.text_encoder,
                text_encoder_2=image_generation_pipeline.text_encoder_2, 
                scheduler=image_generation_pipeline.scheduler, unet=image_generation_pipeline.unet, vae=image_generation_pipeline.vae, device=args.device,
                latents=refined_latents.clone().detach(), height=args.height, width=args.width, num_inference_steps=args.n_steps
            )

            if args.evaluate_original_image:
                original_target = to_pil(original_image.squeeze(0).to(torch.float32))
                original_target.save(f'{dir}/{seeds_in_this_val_turn}s_{val_prompt_idx}p_original.png')

            refined_target = to_pil(refined_image.squeeze(0).to(torch.float32))
            refined_target.save(f'{dir}/{seeds_in_this_val_turn}s_{val_prompt_idx}p_refined.png')
            if args.evaluate_original_image:
                original_score = evaluation_model.another_evaluate(prompt[0], original_image)
                original_score_list.append(original_score)
            refined_score = evaluation_model.another_evaluate(prompt[0], refined_image)
            refined_score_list.append(refined_score)
        else:
            if args.evaluate_original_image:
                original_score = evaluation_model.evaluate(prompt[0], image_path=f'{args.preload_image_path}/{seeds_in_this_val_turn}s_{val_prompt_idx}p_original.png')
            refined_score = evaluation_model.evaluate(prompt[0], image_path=f'{args.preload_image_path}/{seeds_in_this_val_turn}s_{val_prompt_idx}p_refined.png')
        
        if not args.save_image:
            if args.evaluate_original_image:
                original_score_list.append(original_score)
            refined_score_list.append(refined_score)

        torch.cuda.empty_cache()

    if args.save_image:
        if args.evaluate_original_image:    
            f.write("Original:\n")
            f.write(", ".join(f"{score:.2f}" for score in original_score_list) + "\n")
            f.write(f"AVG: {(sum(original_score_list)/len(original_score_list)):.4f}\n")
            f.write(f"STD: {torch.tensor(original_score_list, dtype=torch.float).std().item():.6f}\n\n")

        f.write("Refined:\n")
        f.write(", ".join(f"{score:.2f}" for score in refined_score_list) + "\n")
        f.write(f"AVG: {(sum(refined_score_list)/len(refined_score_list)):.4f}\n")
        f.write(f"STD: {torch.tensor(refined_score_list, dtype=torch.float).std().item():.6f}\n\n")
        end_time = time.time()
        elapsed_time = end_time - start_time
        f.write(f"Running time: {elapsed_time/3600:.2f} h")
        return

    if args.evaluate_original_image:    
        f.write("Original:\n")
        f.write(", ".join(f"{score:.2f}" for score in original_score_list) + "\n")
        f.write(f"AVG: {(sum(original_score_list)/len(original_score_list)):.4f}\n")
        f.write(f"STD: {torch.tensor(original_score_list, dtype=torch.float).std().item():.6f}\n\n")

    f.write("Refined:\n")
    f.write(", ".join(f"{score:.2f}" for score in refined_score_list) + "\n")
    f.write(f"AVG: {(sum(refined_score_list)/len(refined_score_list)):.4f}\n")
    f.write(f"STD: {torch.tensor(refined_score_list, dtype=torch.float).std().item():.6f}\n\n")

    if args.evaluate_original_image:
        mean, std = separate_score_per_prompt(original_score_list, len(prompts_list), len(val_seeds))
        f.write(", ".join(f"{score:.2f}" for score in mean))
        f.write("     " + ", ".join(f"{score:.2f}" for score in std) + "\n")
    mean, std = separate_score_per_prompt(refined_score_list, len(prompts_list), len(val_seeds))
    f.write(", ".join(f"{score:.2f}" for score in mean))
    f.write("     " + ", ".join(f"{score:.2f}" for score in std) + "\n")

        
    end_time = time.time()
    elapsed_time = end_time - start_time
    f.write(f"Running time: {elapsed_time/3600:.2f} h")

def separate_score_per_prompt(score_list, num_prompts, num_seeds):
    score_array = torch.tensor(score_list, dtype=torch.float).reshape(num_seeds, num_prompts)
    results = torch.sum(score_array, dim=0) / num_seeds
    std = torch.std(score_array, dim=0)
    return list(results), list(std)


if __name__ == "__main__":
    args = parse_args()
    normal_test(args)
