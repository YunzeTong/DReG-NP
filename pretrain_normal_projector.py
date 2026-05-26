import os
import torch
from torch import optim
import torch.nn.functional as F
import argparse
from diffusers import StableDiffusionXLPipeline
from safetensors.torch import save_file
from torchvision import transforms
import time

from models.NoiseProjector import NoiseProjector
from utils.seed_logits_dataset import SeedDataset_MultiPrompts, only_prompt_collate_fn
from utils.tool_utils import set_seed
from utils.utils_with_computing_grad import generate_img_with_XL_no_grad

from models.VAE import VAE_tail, VAE_decoder

def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Pretrain Noise Projector")
    
    parser.add_argument("--save_checkpoint_path", type=str, required=True)
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--n_steps", type=int, default=40)
    parser.add_argument("--global_seed", type=int, default=2025)

    # training configuration
    parser.add_argument("--epoch", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_validation_interval", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--loss_type", type=str, default=None)
    parser.add_argument("--lambda_loss", type=float, default=1000)
    parser.add_argument("--num_selected_dim", type=int, default=1024)

    parser.add_argument("--compose_latent_with_random_noise", action="store_true") # only used when loss_type is VAE_tail

    # rating model
    parser.add_argument("--num_experts", type=int, default=8)
    parser.add_argument("--top_k", type=int, default=2)

    # data configuration
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--multi_prompts_path", type=str, default=None)
    parser.add_argument("--start_training_seed", type=int)
    parser.add_argument("--final_training_seed", type=int)
    parser.add_argument("--start_val_seed", type=int)
    parser.add_argument("--final_val_seed", type=int)
    parser.add_argument("--path2logits", type=str)

    parser.add_argument("--torch_dtype", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")

    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()

    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    return args

def extract_patches(x, patch_size=16):
    B, C, H, W = x.shape
    assert H % patch_size == 0 and W % patch_size == 0, "H and W must be divisible by patch_size"

    x = x.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
    x = x.permute(0, 2, 3, 1, 4, 5)  # -> (B, n_patches_h, n_patches_w, C, patch_H, patch_W)
    x = x.contiguous().view(-1, C * patch_size * patch_size)  # flatten: (B * n_patches, patch_dim)
    return x

def warmup_cuda():
    _ = torch.zeros(1, device='cuda')

def gaussian_kernel(x, y, sigma=1.0):
    """
    x: (batch_size, latent_dim)
    y: (batch_size, latent_dim)
    """
    x = x.unsqueeze(1)  # (batch_size, 1, latent_dim)
    y = y.unsqueeze(0)  # (1, batch_size, latent_dim)
    return torch.exp(-((x - y)**2).sum(dim=2) / (2 * sigma**2))

def compute_mmd(x, y, sigma=1.0):
    K_xx = gaussian_kernel(x, x, sigma).mean()
    K_yy = gaussian_kernel(y, y, sigma).mean()
    K_xy = gaussian_kernel(x, y, sigma).mean()
    mmd_loss = K_xx + K_yy - 2 * K_xy
    return mmd_loss

def compute_multi_scale_mmd(x, y, sigma_list=[1, 10, 100, 1000]):
    mmd = 0
    for sigma in sigma_list:
        mmd += compute_mmd(x, y, sigma=sigma)
    return mmd / len(sigma_list)


def main(args):
    warmup_cuda() # to determine the experimental results, avoid stochastic computing
    start_time = time.time()

    torch.set_num_threads(2)

    set_seed(args.global_seed)

    torch_dtype = torch.float16
    if args.torch_dtype == "bfloat16":
        torch_dtype = torch.bfloat16
    elif args.torch_dtype == "float32":
        torch_dtype = torch.float32

    args.save_checkpoint_path += f"_{args.loss_type}_{args.lambda_loss}_{args.lr}"
    os.makedirs(f"{args.save_checkpoint_path}", exist_ok=True)
    f = open(f"{args.save_checkpoint_path}/record.txt", "w+")
    f.write(f"{args}\n")

    text_embed_dim=2048 # XL
    base_channels = args.height // 8
    out_channels = args.height // 8

    # load model
    # 1. load our noise projector
    noise_projector = NoiseProjector(h=args.height//8, w=args.height//8, 
                                     base_channels=base_channels, out_channels=out_channels, 
                                     text_embed_dim=text_embed_dim
                                    ).to(args.device, dtype=torch_dtype)
    
    optimizer = optim.AdamW(noise_projector.parameters(), lr=args.lr)


    if args.loss_type == "VAE_tail":
        VAE_tail_model = VAE_tail().to(args.device, dtype=torch_dtype)
        VAE_decode_model = VAE_decoder().to(args.device, dtype=torch_dtype)
        print("load VAE tail")
        optimizer = optim.AdamW(list(noise_projector.parameters()) 
                                + list(VAE_tail_model.parameters())
                                + list(VAE_decode_model.parameters()),
                                lr=args.lr)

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

    # prepare input, specify seed
    training_seeds = range(args.start_training_seed, args.final_training_seed)
    training_seeds = list(training_seeds) 


    assert args.multi_prompts_path is not None
    prompts_list = []
    with open(args.multi_prompts_path, 'r', encoding='utf-8') as file:
        for line in file:
            stripped_line = line.strip()
            if stripped_line:
                prompts_list.append(stripped_line)


    val_seeds = range(args.start_val_seed, args.final_val_seed)
    val_seeds = list(val_seeds)
    print("Used validation samples:", val_seeds)
    
    train_dataset = SeedDataset_MultiPrompts(args.path2logits, training_seeds, prompt_list=prompts_list,
                                             pipeline=image_generation_pipeline, device=args.device, 
                                            h=args.height//8, w=args.width//8, torch_dtype=torch_dtype)
    val_dataset = SeedDataset_MultiPrompts(args.path2logits, val_seeds, prompt_list=prompts_list, 
                                            pipeline=image_generation_pipeline, device=args.device, 
                                            h=args.height//8, w=args.width//8, torch_dtype=torch_dtype)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        collate_fn=lambda examples: only_prompt_collate_fn(examples),
        batch_size=args.batch_size,
        num_workers=0,
        shuffle=True
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        collate_fn=lambda examples: only_prompt_collate_fn(examples),
        batch_size=1,
        num_workers=0
    )

    to_pil = transforms.ToPILImage()

    image_generation_pipeline.to("cpu")


    best_total_loss = float("inf")
    noise_projector.train()
    for epoch_i in range(args.epoch):
        epoch_total_loss, epoch_distributional_loss = 0.0, 0.0
        epoch_reconstruct_loss = 0.0
        for i, batch in enumerate(train_loader):
            optimizer.zero_grad()
                
            latents, text_embed = batch["latents"].to(args.device), batch["text_embed"].to(args.device)
            refined_latents = noise_projector(latents, text_embed)

            distributional_loss = 0.0
            reconstruct_loss = 0.0
            if args.loss_type == "mmd":
                # deprecated method
                flattened_refined_latents = refined_latents.reshape(refined_latents.shape[0], -1)
                indices = torch.randperm(flattened_refined_latents.shape[1])[:args.num_selected_dim]
                sampled_latent = flattened_refined_latents[:, indices]
                sampled_normal = latents.reshape(latents.shape[0], -1)[:, indices]
                distributional_loss = args.lambda_loss * compute_multi_scale_mmd(sampled_latent, sampled_normal)
            elif args.loss_type == "VAE_tail":
                mu, std, logvar = VAE_tail_model(refined_latents)
                kl_per_pixel = 0.5 * (mu.pow(2) + std.pow(2) - logvar - 1)
                distributional_loss = args.lambda_loss * kl_per_pixel.mean()

                if args.compose_latent_with_random_noise:
                    z = mu + std * torch.randn_like(latents)
                else:
                    z = mu + std * latents
                reconstruct_latents = VAE_decode_model(z)
                reconstruct_loss = F.mse_loss(reconstruct_latents, refined_latents, reduction="mean")

            total_loss = distributional_loss + reconstruct_loss

            total_loss.backward()

            optimizer.step()

            epoch_total_loss += total_loss.item()
            epoch_distributional_loss += distributional_loss.item() if distributional_loss != 0 else distributional_loss
            epoch_reconstruct_loss += reconstruct_loss.item() if reconstruct_loss != 0 else reconstruct_loss


        epoch_total_loss /= len(train_loader.dataset)
        epoch_distributional_loss /= len(train_loader.dataset)
        epoch_reconstruct_loss /= len(train_loader.dataset)
        f.write(f"Epoch {epoch_i}: Total: {epoch_total_loss:.4f}, Distribution loss: {epoch_distributional_loss:.4f}, Reconstruct: {epoch_reconstruct_loss:.4f}\n")
        f.flush()
        print(f"Epoch {epoch_i}: Total: {epoch_total_loss:.4f}, Distribution loss: {epoch_distributional_loss:.4f}")


        if epoch_total_loss < best_total_loss:
            noise_projector.eval()
            image_generation_pipeline.to(args.device)
            
            os.makedirs(f"{args.save_checkpoint_path}/model", exist_ok=True)
            f.write(f"Update in Epoch {epoch_i}, {epoch_total_loss:.4f} < {best_total_loss:.4f}\n")
            print(f"Update in Epoch {epoch_i}, {epoch_total_loss:.4f} < {best_total_loss:.4f}\n")
            f.flush()
            best_total_loss = epoch_total_loss
            save_file(noise_projector.state_dict(), f"{args.save_checkpoint_path}/model/{epoch_i}.safetensors")
            save_file(noise_projector.state_dict(), f"{args.save_checkpoint_path}/model/best.safetensors")
            save_file(VAE_tail_model.state_dict(), f"{args.save_checkpoint_path}/model/{epoch_i}_tail.safetensors")
            save_file(VAE_tail_model.state_dict(), f"{args.save_checkpoint_path}/model/best_tail.safetensors")

            # validation process
            dir = f"{args.save_checkpoint_path}/val/{epoch_i}"
            os.makedirs(dir, exist_ok=True)

            for val_i, val_batch in enumerate(val_loader):

                val_latents, val_text_embed = val_batch["latents"].to(args.device), val_batch["text_embed"].to(args.device)
                seeds_in_this_val_turn = val_batch["seed_in_generator"][0]
                prompt = val_batch["prompt"]

                val_refined_latents = noise_projector(val_latents, val_text_embed)

                if args.loss_type == "VAE_tail":
                    val_mu, val_std, val_logvar = VAE_tail_model(val_refined_latents)
                    val_refined_latents = val_mu + val_std * val_latents

                val_prompt_idx = prompts_list.index(prompt[0])

                if epoch_i == 0:
                    original_image = generate_img_with_XL_no_grad(
                        prompt, prompt_2=None, tokenizer=image_generation_pipeline.tokenizer, 
                        tokenizer_2=image_generation_pipeline.tokenizer_2, 
                        text_encoder=image_generation_pipeline.text_encoder,
                        text_encoder_2=image_generation_pipeline.text_encoder_2, 
                        scheduler=image_generation_pipeline.scheduler, unet=image_generation_pipeline.unet, vae=image_generation_pipeline.vae, device=args.device,
                        latents=val_latents.clone().detach(), height=args.height, width=args.width, num_inference_steps=args.n_steps
                    )
                    original_image = to_pil(original_image.squeeze(0).to(torch.float32))
                    original_image.save(f'{dir}/{seeds_in_this_val_turn}s_{val_prompt_idx}p_original.png')


                refined_image = generate_img_with_XL_no_grad(
                    prompt, prompt_2=None, tokenizer=image_generation_pipeline.tokenizer, 
                    tokenizer_2=image_generation_pipeline.tokenizer_2, 
                    text_encoder=image_generation_pipeline.text_encoder,
                    text_encoder_2=image_generation_pipeline.text_encoder_2, 
                    scheduler=image_generation_pipeline.scheduler, unet=image_generation_pipeline.unet, vae=image_generation_pipeline.vae, device=args.device,
                    latents=val_refined_latents.clone().detach(), height=args.height, width=args.width, num_inference_steps=args.n_steps
                )

                refined_target = to_pil(refined_image.squeeze(0).to(torch.float32))
                refined_target.save(f'{dir}/{seeds_in_this_val_turn}s_{val_prompt_idx}p_refined.png')

            image_generation_pipeline.to("cpu")
            noise_projector.train()

    end_time = time.time()
    elapsed_time = end_time - start_time
    f.write(f"Running time: {elapsed_time/3600:.2f} h")


if __name__ == "__main__":

    args = parse_args()
    main(args)


