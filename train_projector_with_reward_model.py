import os
import torch
from torch import optim
import torch.nn.functional as F
import argparse
from torch.optim.lr_scheduler import OneCycleLR
from diffusers import StableDiffusionXLPipeline
from safetensors.torch import save_file, load_file 
from torchvision import transforms
import math
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
import time
from torch.nn.utils import clip_grad_norm_

from models.NoiseProjector import NoiseProjector
from models.NoiseRewardModel import NoiseRewardModel
from models.VAE import VAE_tail

from utils.seed_logits_dataset import collate_fn, SeedwithLogitsDataset_MultiPrompts, ValSeedwithLogitsDataset_MultiPrompts
from utils.tool_utils import set_seed, calculate_model_params, resize_image
from utils.utils_with_computing_grad import generate_img_with_XL_no_grad
from pretrain_normal_projector import compute_multi_scale_mmd

from eval_metrics.eval_Qwen import whole_prompt_evaluation_template, get_responses_with_Qwen_independently

def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Train noise projector with reward model")
    
    parser.add_argument("--save_checkpoint_path", type=str, required=True)
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--n_steps", type=int, default=40)
    parser.add_argument("--global_seed", type=int, default=2025)

    # training configuration
    parser.add_argument("--epoch", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=1)
    parser.add_argument("--num_validation_interval", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--pretrain_projector_path", type=str, default=None)
    parser.add_argument("--loss_type", type=str, default=None)
    parser.add_argument("--sample_weight_type", type=str, default=None)
    parser.add_argument("--max_sample_weight", type=int, default=10)
    parser.add_argument("--reverse", action="store_true")

    parser.add_argument("--lambda_constraint", type=float, default=1)
    parser.add_argument("--constraint_type", type=str, default="MSE")
    parser.add_argument("--num_selected_dim", type=int, default=1024)
    parser.add_argument("--compose_latent_with_random_noise", action="store_true")
    parser.add_argument("--VAE_tail_path", type=str, default=None)
    parser.add_argument("--finetuned_model_arch", type=str, default=None)

    parser.add_argument("--clip_gradient", action="store_true")
    parser.add_argument("--clip_max_grad_norm", type=float, default=1.0)
    parser.add_argument("--lambda_kl", type=float, default=1)
    parser.add_argument("--control_model_update", action="store_true")

    parser.add_argument("--use_scheduler", action="store_true")

    # rating model
    parser.add_argument("--num_experts", type=int, default=8)
    parser.add_argument("--top_k", type=int, default=2)

    parser.add_argument("--save_checkpoint", action="store_true")

    # data configuration
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--multi_prompts_path", type=str, default=None)
    parser.add_argument("--start_training_seed", type=int)
    parser.add_argument("--final_training_seed", type=int)
    parser.add_argument("--start_val_seed", type=int)
    parser.add_argument("--final_val_seed", type=int, default=15)
    parser.add_argument("--use_good_compare_samples", action="store_true")
    parser.add_argument("--image_size_for_VLM", type=int, default=256)
    parser.add_argument("--path2filtered_token", type=str)

    parser.add_argument("--path2logits", type=str)
    parser.add_argument("--original_logits_from_preloading", action="store_true")

    parser.add_argument("--reward_model_path", type=str)

    parser.add_argument("--torch_dtype", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--validate_model_device", type=str, default="cuda")

    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()

    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    return args


def whole_train(args):

    start_time = time.time()

    torch.set_num_threads(2)

    set_seed(args.global_seed)

    torch_dtype = torch.float16
    if args.torch_dtype == "bfloat16":
        torch_dtype = torch.bfloat16
    elif args.torch_dtype == "float32":
        torch_dtype = torch.float32

    args.save_checkpoint_path += f"_{args.lambda_constraint}{args.constraint_type}_{args.loss_type}_{'reverse' if args.reverse else 'normal'}_{args.lr}_{args.sample_weight_type}_{args.max_sample_weight}"
    os.makedirs(f"{args.save_checkpoint_path}", exist_ok=True)
    if os.path.exists(f"{args.save_checkpoint_path}/record.txt"):
        with open(f"{args.save_checkpoint_path}/record.txt", "r", encoding="utf-8") as f:
            line_count = sum(1 for _ in f)
        if line_count > 10:
            print("[Already trained] Existed record")
        return
    f = open(f"{args.save_checkpoint_path}/record.txt", "w+")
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

    if args.constraint_type.find("VAE_normalize") == -1:
        past_projector = NoiseProjector(h=args.height//8, w=args.width//8, 
                                        base_channels=base_channels, out_channels=out_channels, 
                                        text_embed_dim=text_embed_dim
                                        ).to(args.device, dtype=torch_dtype)
        past_projector.load_state_dict(noise_projector.state_dict())
        print("Use a past projector")
        f.write("Use a past projector\n")
        past_projector.train()
        for params in past_projector.parameters():
            params.requires_grad = False
        if args.finetuned_model_arch == "projector_with_VAE_tail":
            past_VAE_normalizer = VAE_tail().to(args.device, dtype=torch_dtype)
            past_VAE_normalizer.load_state_dict(load_file(args.VAE_tail_path))
            print("Past projector loading with VAE tail")
            f.write("Past projector loading with VAE tail\n")
            past_VAE_normalizer.train()
            for params in past_VAE_normalizer.parameters():
                params.requires_grad = False
    else:
        print("not use past projector")
        f.write("not use past projector\n")

    # load rating model
    noise_reward_model = NoiseRewardModel(h=args.height//8, w=args.width//8, 
                                          base_channels=base_channels, out_channels=out_channels,
                                          text_embed_dim=text_embed_dim, num_experts=args.num_experts, top_k=args.top_k
                                         ).to(args.device, dtype=torch_dtype)
    noise_reward_model.load_state_dict(load_file(args.reward_model_path))
    print(f"Num for infomixer: {calculate_model_params(noise_reward_model.info_conditioner)}")
    print(f"Num for MoE: {calculate_model_params(noise_reward_model.moe)}")
    print(f"Num for projection layer: {calculate_model_params(noise_reward_model.projection_layer)}")

    # 2. load SDXL pipeline for perparing text embedding and further image sampling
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

    
    VLM_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        torch_dtype=torch_dtype
    ).to("cpu") # .to(args.validate_model_device)
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

    # prepare input, specify seed
    training_seeds = range(args.start_training_seed, args.final_training_seed)


    assert args.multi_prompts_path is not None
    prompts_list = []
    with open(args.multi_prompts_path, 'r', encoding='utf-8') as file:
        for line in file:
            stripped_line = line.strip()
            if stripped_line:
                prompts_list.append(stripped_line)

    print("Used training samples:", training_seeds)

    val_seeds = range(args.start_val_seed, args.final_val_seed)
    val_seeds = list(val_seeds)
    print("Used validation samples:", val_seeds)
    
    
    filtered_token_list = []
    if args.path2filtered_token is not None:
        f.write(f"Filter tokens from {args.path2filtered_token}\n")
        with open(args.path2filtered_token, 'r', encoding="utf-8") as file:
            for line in file:
                stripped_line = line.strip()
                if stripped_line:
                    filtered_token_list.append(stripped_line)
    train_dataset = SeedwithLogitsDataset_MultiPrompts(args.path2logits, training_seeds, prompts_list, 
                                            pipeline=image_generation_pipeline, device=args.device, 
                                            filtered_token_list=filtered_token_list,
                                            provide_pair_latents=False, h=args.height//8, w=args.width//8, torch_dtype=torch_dtype)
    val_dataset = ValSeedwithLogitsDataset_MultiPrompts(args.path2logits, val_seeds, prompt_list=prompts_list, 
                                            pipeline=image_generation_pipeline, device=args.device, 
                                            h=args.height//8, w=args.width//8, torch_dtype=torch_dtype)

    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        collate_fn=lambda examples: collate_fn(examples),
        batch_size=args.batch_size,
        num_workers=0,
        shuffle=True
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        collate_fn=lambda examples: collate_fn(examples),
        batch_size=1,
        num_workers=0,
    )

    to_pil = transforms.ToPILImage()

    if args.finetuned_model_arch == "projector_with_VAE_tail":
        VAE_normalizer = VAE_tail().to(args.device, dtype=torch_dtype)
        if args.VAE_tail_path is not None:
            VAE_normalizer.load_state_dict(load_file(args.VAE_tail_path))
            print(f"Load VAE tail from: {args.VAE_tail_path}")
            f.write(f"Load VAE tail from: {args.VAE_tail_path}\n")
        else:
            print("train VAE tail from scratch")
            f.write("Not load VAE tail, train from scratch")
        
    if args.finetuned_model_arch == "pure_projector":
        optimizer = optim.AdamW(noise_projector.parameters(), lr=args.lr)
    elif args.finetuned_model_arch == "projector_with_VAE_tail":
        optimizer = optim.AdamW(list(noise_projector.parameters()) + list(VAE_normalizer.parameters()),
                                lr=args.lr)

    if args.use_scheduler:
        scheduler = OneCycleLR(optimizer, max_lr=args.lr, steps_per_epoch=len(train_loader), epochs=args.epoch)

    weight_vector = torch.arange(11, dtype=torch_dtype, requires_grad=False, device=args.device).reshape(11, 1)
    weight_vector[-1, :] = 0

    # training process
    K = math.log(5) / 9
    A = 5.0
    noise_reward_model.eval()
    best_loss = float("inf")
    for epoch_i in range(args.epoch):

        epoch_loss = 0.0
        epoch_logits_loss, epoch_constraint_loss, epoch_update_control_loss = 0.0, 0.0, 0.0
        noise_projector.train()

        for i, batch in enumerate(train_loader):
            
            optimizer.zero_grad()
            
            latents, text_embed = batch["latents"].to(args.device), batch["text_embed"].to(args.device)
            token_embed, token_logit = batch["token_embed"].to(args.device), batch["token_logit"].to(args.device)

            refined_latents = noise_projector(latents, text_embed)

            if args.finetuned_model_arch == "projector_with_VAE_tail":
                mu, std, logvar = VAE_normalizer(refined_latents)
                if not args.compose_latent_with_random_noise:
                    refined_latents = mu + std * latents
                else:
                    refined_latents = mu + std * torch.randn_like(latents)

            raw_pred_logits_refined = noise_reward_model(refined_latents, token_embed)
            prob_logits_refined = F.softmax(raw_pred_logits_refined, dim=1)

            if not args.original_logits_from_preloading:
                raw_pred_logits_original = noise_reward_model(latents, token_embed)
                prob_logits_original = F.softmax(raw_pred_logits_original, dim=1)
            else:
                prob_logits_original = F.softmax(token_logit, dim=1)

            # 
            pred_refined_class = prob_logits_refined.argmax(dim=1, keepdim=True)
            if args.sample_weight_type == "convex":
                weights = (A * torch.exp(-K * pred_refined_class)).detach()
            elif args.sample_weight_type == "concave":
                weights = (1 + args.max_sample_weight - args.max_sample_weight ** (pred_refined_class / 9)).detach()
                # add for 11 class
                weights[weights < 1] = 5

            logits_loss = 0.0
            if args.loss_type == "PPO":
                score_per_token_refined_noise = prob_logits_refined @ weight_vector # (N, 1)
                score_per_token_original_noise = prob_logits_original @ weight_vector[:-1, :] # (N, 1)
                score_subtraction = score_per_token_refined_noise - score_per_token_original_noise           

                logits_loss = torch.log(1 + torch.exp(-args.beta * score_subtraction))
                logits_loss = torch.sum(logits_loss * weights)
            elif args.loss_type == "CE":
                target = (torch.ones((raw_pred_logits_refined.shape[0],), dtype=int) * 9).to(args.device)
                logits_loss = F.cross_entropy(raw_pred_logits_refined, target, reduction="none") 
                logits_loss = torch.sum(logits_loss * weights)
            elif args.loss_type == "mix":
                CE_loss = F.cross_entropy(raw_pred_logits_refined, (torch.ones((raw_pred_logits_refined.shape[0],), dtype=int) * 9).to(args.device), reduction="none").reshape(-1, 1) 

                score_per_token_refined_noise = prob_logits_refined @ weight_vector # (N, 1)
                score_per_token_original_noise = prob_logits_original @ weight_vector # (N, 1)

                score_subtraction = score_per_token_refined_noise - score_per_token_original_noise
                PPO_loss = torch.log(1 + torch.exp(-args.beta * score_subtraction))

                if not args.reverse:
                    loss_from_PPO = PPO_loss * (pred_refined_class > 4).to(torch.int) * weights
                    loss_from_CE = CE_loss * (pred_refined_class < 5).to(torch.int) * weights
                else:
                    loss_from_PPO = PPO_loss * (pred_refined_class < 5).to(torch.int) * weights
                    loss_from_CE = CE_loss * (pred_refined_class > 4).to(torch.int) * weights
                PPO_loss = torch.sum(loss_from_PPO)
                CE_loss = torch.sum(loss_from_CE)

                logits_loss = PPO_loss + CE_loss
            else:
                assert False, "please specify loss type"

            constraint_loss = 0.0
            
            if args.constraint_type == "MSE":
                # deprecated method
                past_refined_latents = past_projector(latents, text_embed).detach()
                constraint_loss = args.lambda_constraint * F.mse_loss(refined_latents, past_refined_latents)
            elif args.constraint_type == "MMD":
                # deprecated method
                past_refined_latents = past_projector(latents, text_embed).detach()
                flattened_refined_latents = refined_latents.reshape(refined_latents.shape[0], -1)
                indices = torch.randperm(flattened_refined_latents.shape[1])[:args.num_selected_dim]
                sampled_new = flattened_refined_latents[:, indices]
                sampled_old = past_refined_latents.reshape(past_refined_latents.shape[0], -1)[:, indices]
                mmd_loss = args.lambda_constraint * compute_multi_scale_mmd(sampled_new, sampled_old)
                mean_loss = (flattened_refined_latents.mean(dim=0)**2).mean()
                var_loss = ((flattened_refined_latents.var(dim=0) - 1)**2).mean()
                constraint_loss = mmd_loss + mean_loss + var_loss
            elif args.constraint_type == "VAE_normalize" or args.constraint_type == "VAE_and_ctrl":
                kl_per_pixel = 0.5 * (mu.pow(2) + std.pow(2) - logvar - 1)
                constraint_loss = args.lambda_constraint * kl_per_pixel.mean()

            update_control_loss = 0.0
            if args.control_model_update:
                past_refined_latents = past_projector(latents, text_embed).detach()
                if args.finetuned_model_arch == "projector_with_VAE_tail":
                    past_mu, past_std, _ = past_VAE_normalizer(past_refined_latents)
                    if not args.compose_latent_with_random_noise:
                        past_refined_latents = past_mu + past_std * latents
                    else:
                        past_refined_latents = past_mu + past_std * torch.randn_like(latents)
                    past_refined_latents = past_refined_latents.detach()
                
                eps = 1e-8
                flattened_past_refined_latents = past_refined_latents.reshape(past_refined_latents.shape[0], -1)
                flattened_refined_latents = refined_latents.reshape(refined_latents.shape[0], -1)

                flattened_past_refined_latents = F.softmax(flattened_past_refined_latents, dim=1)
                flattened_refined_latents = F.softmax(flattened_refined_latents, dim=1)

                flattened_past_refined_latents = torch.clamp(flattened_past_refined_latents, eps, 1)
                flattened_refined_latents = torch.clamp(flattened_refined_latents, eps, 1)

                kl = (flattened_past_refined_latents * (flattened_past_refined_latents.log() - flattened_refined_latents.log())).sum(dim=1).sum()

                update_control_loss = args.lambda_kl * kl

            total_loss = logits_loss + constraint_loss + update_control_loss

            total_loss.backward()
            if args.clip_gradient:
                clip_grad_norm_(list(noise_projector.parameters()) + list(VAE_normalizer.parameters()), max_norm=args.clip_max_grad_norm)
            optimizer.step()
            
            if args.use_scheduler:
                scheduler.step()

            epoch_loss += total_loss.item()
            epoch_logits_loss += logits_loss.item()
            epoch_constraint_loss += constraint_loss.item() if constraint_loss != 0 else constraint_loss
            epoch_update_control_loss += update_control_loss.item() if update_control_loss != 0 else update_control_loss

        if args.use_scheduler:
            current_lr = scheduler.get_last_lr()[0]
            f.write(f"--- epoch {epoch_i}, lr: {current_lr:.7f}\n")


        epoch_loss /= len(train_loader.dataset)
        epoch_logits_loss /= len(train_loader.dataset)
        epoch_constraint_loss /= len(train_loader.dataset)
        epoch_update_control_loss /= len(train_loader.dataset)
        f.write(f"Epoch {epoch_i}: {epoch_loss:.4f}; logits: {epoch_logits_loss:.4f} , Constraint loss: {epoch_constraint_loss:.4f}, Update control loss: {epoch_update_control_loss:.4f}\n")
        print(f"Epoch {epoch_i}: {epoch_loss:.4f}\n")
        f.write(f"unweighted constraint loss: {(epoch_constraint_loss/args.lambda_constraint):.4f} \n")
        f.flush()

        if epoch_i % args.num_validation_interval == 0:
            os.makedirs(f"{args.save_checkpoint_path}/model", exist_ok=True)
            if args.save_checkpoint:
                save_file(noise_projector.state_dict(), f"{args.save_checkpoint_path}/model/{epoch_i}.safetensors")
                if args.finetuned_model_arch == "projector_with_VAE_tail":
                    save_file(VAE_normalizer.state_dict(), f"{args.save_checkpoint_path}/model/{epoch_i}_tail.safetensors")
            if epoch_loss < best_loss:
                f.write(f"Update in Epoch {epoch_i}, {epoch_loss:.4f} < {best_loss:.4f}\n")
                print(f"Update in Epoch {epoch_i}, {epoch_loss:.4f} < {best_loss:.4f}\n")
                f.flush()
                best_loss = epoch_loss
                if args.save_checkpoint:
                    save_file(noise_projector.state_dict(), f"{args.save_checkpoint_path}/model/best.safetensors")

                    if args.finetuned_model_arch == "projector_with_VAE_tail":
                        save_file(VAE_normalizer.state_dict(), f"{args.save_checkpoint_path}/model/best_tail.safetensors")

            if len(val_loader.dataset) <= 50:
                # validation process
                dir = f"{args.save_checkpoint_path}/val/{epoch_i}"
                os.makedirs(dir, exist_ok=True)

                noise_projector.eval()
                VLM_model.to(torch.device(args.validate_model_device))
                val_score_list = []
                for val_i, val_batch in enumerate(val_loader):

                    latents, text_embed = val_batch["latents"].to(args.device), val_batch["text_embed"].to(args.device)
                    seeds_in_this_val_turn = val_batch["seed_in_generator"][0]
                    prompt = val_batch["prompt"]

                    refined_latents = noise_projector(latents, text_embed)

                    if args.finetuned_model_arch == "projector_with_VAE_tail":
                        mu, std, _ = VAE_normalizer(refined_latents)
                        refined_latents = mu + std * latents


                    refined_image = generate_img_with_XL_no_grad(
                        prompt, prompt_2=None, tokenizer=image_generation_pipeline.tokenizer, 
                        tokenizer_2=image_generation_pipeline.tokenizer_2, 
                        text_encoder=image_generation_pipeline.text_encoder,
                        text_encoder_2=image_generation_pipeline.text_encoder_2, 
                        scheduler=image_generation_pipeline.scheduler, unet=image_generation_pipeline.unet, vae=image_generation_pipeline.vae, device=args.device,
                        latents=refined_latents.clone().detach(), height=args.height, width=args.width, num_inference_steps=args.n_steps
                    )

                    val_prompt_idx = prompts_list.index(prompt[0])
                    refined_target = to_pil(refined_image.squeeze(0).to(torch.float32))
                    refined_target.save(f'{dir}/{seeds_in_this_val_turn}s_{val_prompt_idx}p_refined.png')
                    
                    refined_image = refined_image.squeeze(0)
                    refined_image = resize_image(refined_image, args.image_size_for_VLM)
                    refined_image_ = refined_image.to(dtype=torch_dtype)
                    conversation = whole_prompt_evaluation_template(prompt[0], processor)
                    generated_text = get_responses_with_Qwen_independently(refined_image_, conversation, processor, VLM_model, torch_dtype)
                    val_score_list.append(int(generated_text))

                f.write(f"Epoch {epoch_i} Validation" + "\n")
                f.write(", ".join(f"{score:.2f}" for score in val_score_list) + "\n")
                f.write(f"AVG: {(sum(val_score_list)/len(val_score_list)):.4f}\n\n")
                VLM_model.to("cpu")
                torch.cuda.empty_cache()
                f.flush()


                noise_projector.train()
        
        torch.cuda.empty_cache()
            
    VLM_model.to(torch.device(args.validate_model_device))
    val_score_list = []
    for val_i, val_batch in enumerate(val_loader):

        latents, text_embed = val_batch["latents"].to(args.device), val_batch["text_embed"].to(args.device)
        seeds_in_this_val_turn = val_batch["seed_in_generator"][0]
        prompt = val_batch["prompt"]


        original_image = generate_img_with_XL_no_grad(
            prompt, prompt_2=None, tokenizer=image_generation_pipeline.tokenizer, 
            tokenizer_2=image_generation_pipeline.tokenizer_2, 
            text_encoder=image_generation_pipeline.text_encoder,
            text_encoder_2=image_generation_pipeline.text_encoder_2, 
            scheduler=image_generation_pipeline.scheduler, unet=image_generation_pipeline.unet, vae=image_generation_pipeline.vae, device=args.device,
            latents=latents.clone().detach(), height=args.height, width=args.width, num_inference_steps=args.n_steps
        )

        val_prompt_idx = prompts_list.index(prompt[0])

        original_image = original_image.squeeze(0)
        original_image = resize_image(original_image, args.image_size_for_VLM)
        original_image_ = original_image.to(dtype=torch_dtype)
        conversation = whole_prompt_evaluation_template(prompt[0], processor)
        generated_text = get_responses_with_Qwen_independently(original_image_, conversation, processor, VLM_model, torch_dtype)
        val_score_list.append(int(generated_text))

    f.write(f"Original Validation" + "\n")
    f.write(", ".join(f"{score:.2f}" for score in val_score_list) + "\n")
    f.write(f"AVG: {(sum(val_score_list)/len(val_score_list)):.4f}\n\n")
    VLM_model.to("cpu")
    
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    f.write(f"Running time: {elapsed_time/3600:.2f} h")


if __name__ == "__main__":
    args = parse_args()

    whole_train(args)
