import os
import torch
from torch import optim
import torch.nn.functional as F
import argparse
from torch.optim.lr_scheduler import OneCycleLR
from diffusers import StableDiffusionXLPipeline
from safetensors.torch import save_file, load_file 
import time
from models.NoiseRewardModel import NoiseRewardModel
from utils.tool_utils import set_seed, calculate_model_params
from utils.seed_logits_dataset import collate_fn, SeedwithLogitsDataset_MultiPrompts

def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Train a reward model for RL")
    
    parser.add_argument("--save_checkpoint_path", type=str, required=True)
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--n_steps", type=int, default=40)
    parser.add_argument("--global_seed", type=int, default=2025)

    # training configuration
    parser.add_argument("--epoch", type=int, default=20)
    parser.add_argument("--beta", type=float, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--num_validation_interval", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--pretrain_projector_path", type=str, default=None)
    parser.add_argument("--pretrain_reward_model_path", type=str, default=None)

    parser.add_argument("--image_size_for_VLM", type=int, default=256)

    parser.add_argument("--add_ce_constraint", action="store_true")
    parser.add_argument("--add_kl_constraint", action="store_true")

    # reward model
    parser.add_argument("--num_experts", type=int, default=8)
    parser.add_argument("--top_k", type=int, default=2)

    # data configuration
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--multi_prompts_path", type=str, default=None)
    parser.add_argument("--start_training_seed", type=int)
    parser.add_argument("--final_training_seed", type=int)
    parser.add_argument("--start_val_seed", type=int)
    parser.add_argument("--final_val_seed", type=int)
    
    parser.add_argument("--path2logits", type=str, default=None)
    parser.add_argument("--path2filtered_token", type=str)

    parser.add_argument("--torch_dtype", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")

    parser.add_argument("--reward_model_path", type=str, default=None)

    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()

    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    return args

def main(args ):
    start_time = time.time()
    torch.set_num_threads(2)

    set_seed(args.global_seed)

    torch_dtype = torch.float16
    if args.torch_dtype == "bfloat16":
        torch_dtype = torch.bfloat16
    elif args.torch_dtype == "float32":
        torch_dtype = torch.float32

    args.save_checkpoint_path += f"/{args.start_training_seed}_{args.final_training_seed}_{args.final_val_seed}"
    os.makedirs(f"{args.save_checkpoint_path}", exist_ok=True)
    f = open(f"{args.save_checkpoint_path}/record.txt", "w+")
    f.write(f"{args}\n")

    # SDXL configuration
    text_embed_dim = 2048
    base_channels = args.height // 8
    out_channels = args.height // 8

    # load rating model
    noise_reward_model = NoiseRewardModel(h=args.height//8, w=args.width//8, 
                                          base_channels=base_channels, out_channels=out_channels,
                                          text_embed_dim=text_embed_dim, num_experts=args.num_experts, top_k=args.top_k
                                         ).to(args.device, dtype=torch_dtype)
    print(f"Num for infomixer: {calculate_model_params(noise_reward_model.info_conditioner)}")
    print(f"Num for MoE: {calculate_model_params(noise_reward_model.moe)}")
    print(f"Num for projection layer: {calculate_model_params(noise_reward_model.projection_layer)}")
    if args.pretrain_reward_model_path is not None:
        noise_reward_model.load_state_dict(load_file(args.pretrain_reward_model_path))
        f.write(f"Load pretrained rating model from existed path: {args.pretrain_reward_model_path}\n")
    print("load rater")

    # prepare SDXL pipeline
    image_generation_pipeline = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        use_safetensors=True,
        torch_dtype=torch_dtype,
        safety_checker=None
    )
    image_generation_pipeline.to(args.device)

    # prepare dataset
    training_seeds = range(args.start_training_seed, args.final_training_seed)
    assert args.multi_prompts_path is not None
    prompts_list = []
    with open(args.multi_prompts_path, 'r', encoding='utf-8') as file:
        for line in file:
            stripped_line = line.strip()
            if stripped_line:
                prompts_list.append(stripped_line)

    val_seeds = range(args.start_val_seed, args.final_val_seed)

    
    filtered_token_list = []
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
    val_dataset = SeedwithLogitsDataset_MultiPrompts(args.path2logits, val_seeds, prompt_list=prompts_list, 
                                            pipeline=image_generation_pipeline, device=args.device, 
                                            filtered_token_list=filtered_token_list,
                                            provide_pair_latents=False, h=args.height//8, w=args.width//8, torch_dtype=torch_dtype)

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
        batch_size=args.batch_size,
        num_workers=0,
    )
    print("num training samples", len(train_loader.dataset))
    print("num val samples", len(val_loader.dataset))

    optimizer = optim.AdamW(noise_reward_model.parameters(), lr=args.lr) # original 1e-5

    scheduler = OneCycleLR(optimizer, max_lr=args.lr, steps_per_epoch=len(train_loader), epochs=args.epoch)

    min_train_loss = float("inf")
    min_val_loss = float("inf")
    for epoch_i in range(args.epoch):

        epoch_loss = 0.0
        epoch_kl_loss, epoch_ce_loss = 0.0, 0.0
        epoch_correct = 0
        noise_reward_model.train()

        for train_index, batch in enumerate(train_loader):
            
            optimizer.zero_grad()
            latents, text_embed, prompt = batch["latents"].to(args.device), batch["text_embed"].to(args.device), batch["prompt"]
            token_embed, token_logit = batch["token_embed"].to(args.device), batch["token_logit"].to(args.device)

            raw_pred_token_logit = noise_reward_model(latents, token_embed)
            
            kl_loss = 0.0
            if args.add_kl_constraint:
                log_softmax_pred_token_logit = F.log_softmax(raw_pred_token_logit, dim=1)
                normalized_token_logit = F.softmax(token_logit, dim=1)
                kl_loss = F.kl_div(log_softmax_pred_token_logit, normalized_token_logit, reduction="sum")

            ce_loss = 0.0
            if args.add_ce_constraint:
                ce_loss = F.cross_entropy(raw_pred_token_logit, token_logit.argmax(dim=1))

            loss = kl_loss + ce_loss

            loss.backward()
            optimizer.step()

            scheduler.step()

            epoch_loss += loss.item()
            if args.add_kl_constraint:
                epoch_kl_loss += kl_loss.item()
            if args.add_ce_constraint:
                epoch_ce_loss += ce_loss.item()

            _, predicted = torch.max(raw_pred_token_logit, dim=1)
            _, labels = torch.max(token_logit, dim=1)

            epoch_correct += (predicted == labels).sum().item()


        epoch_loss /= len(train_loader)
        epoch_kl_loss /= len(train_loader)
        epoch_ce_loss /= len(train_loader)
        f.write(f"Epoch {epoch_i}: {epoch_loss:.4f}; KL: {epoch_kl_loss:.4f}; CE: {epoch_ce_loss:.4f} \n")
        f.write(f"Epoch {epoch_i}: {(epoch_correct/len(train_loader.dataset)):.2f} {epoch_correct}/{len(train_loader.dataset)} \n")
        f.flush()
        print(f"Epoch {epoch_i}: {epoch_loss:.4f}; KL: {epoch_kl_loss:.4f}; CE: {epoch_ce_loss:.4f}")
        print(f"Epoch {epoch_i}: {(epoch_correct/len(train_loader.dataset)):.2f} {epoch_correct}/{len(train_loader.dataset)}")

        if epoch_i % args.num_validation_interval == 0:
            
            with torch.no_grad():
                noise_reward_model.eval()
                val_loss = 0.0
                val_kl_loss, val_ce_loss = 0.0, 0.0
                val_correct = 0
                num_total_val_samples = 0
                for val_index, val_batch in enumerate(val_loader):

                    val_latents, val_text_embed = val_batch["latents"].to(args.device), val_batch["text_embed"].to(args.device)
                    val_token_embed, val_token_logit = val_batch["token_embed"].to(args.device), val_batch["token_logit"].to(args.device)

                    val_raw_pred_token_logit = noise_reward_model(val_latents, val_token_embed)
                    
                    val_epoch_kl_loss = 0.0
                    if args.add_kl_constraint:
                        val_log_softmax_pred_token_logit = F.log_softmax(val_raw_pred_token_logit, dim=1)
                        val_normalized_token_logit = F.softmax(val_token_logit, dim=1)
                        val_epoch_kl_loss = F.kl_div(val_log_softmax_pred_token_logit, val_normalized_token_logit, reduction="sum")

                    val_epoch_ce_loss = 0.0
                    if args.add_ce_constraint:
                        val_epoch_ce_loss = F.cross_entropy(val_raw_pred_token_logit, val_token_logit.argmax(dim=1))

                    val_epoch_loss = val_epoch_kl_loss + val_epoch_ce_loss

                    val_loss += val_epoch_loss.item()
                    if args.add_kl_constraint:
                        val_kl_loss += val_epoch_kl_loss.item()
                    if args.add_ce_constraint:
                        val_ce_loss += val_epoch_ce_loss.item()

                    _, val_predicted = torch.max(val_raw_pred_token_logit, dim=1)
                    _, val_labels = torch.max(val_token_logit, dim=1)

                    val_correct += (val_predicted == val_labels).sum().item()

                    num_total_val_samples += val_predicted.shape[0]

            val_loss /= num_total_val_samples
            val_kl_loss /= num_total_val_samples
            val_ce_loss /= num_total_val_samples
            
            f.write(f"Epoch {epoch_i}, val loss {val_loss:.2f}; KL: {val_kl_loss:.2f}; CE: {val_ce_loss:.2f}\n")
            f.write(f"Epoch {epoch_i}: {(val_correct/num_total_val_samples):.2f} {val_correct}/{num_total_val_samples} \n")
            print(f"Epoch {epoch_i}, val loss {val_loss:.2f}; KL: {val_kl_loss:.2f}; CE: {val_ce_loss:.2f}")
            print(f"Epoch {epoch_i}: {(val_correct/num_total_val_samples):.2f} {val_correct}/{num_total_val_samples}")
            f.flush()
            # save model
            if val_loss < min_val_loss:
                f.write(f"Epoch {epoch_i}, update model, val loss {val_loss:.2f} < {min_val_loss:.2f}\n")
                f.flush()
                print(f"Epoch {epoch_i}, update model, val loss {val_loss:.2f} < {min_val_loss:.2f}")
                min_val_loss = val_loss
                os.makedirs(f"{args.save_checkpoint_path}/model", exist_ok=True)
                save_file(noise_reward_model.state_dict(), f"{args.save_checkpoint_path}/model/{epoch_i}.safetensors")
                save_file(noise_reward_model.state_dict(), f"{args.save_checkpoint_path}/model/best.safetensors")

            noise_reward_model.train()

        if epoch_loss < min_train_loss:
            f.write(f"Epoch {epoch_i}, minimum train loss {epoch_loss:.2f} < {min_train_loss:.2f}\n\n")
            f.flush()
            print(f"Epoch {epoch_i}, minimum train loss {epoch_loss:.2f} < {min_train_loss:.2f}")
            min_train_loss = epoch_loss
            os.makedirs(f"{args.save_checkpoint_path}/model", exist_ok=True)
            save_file(noise_reward_model.state_dict(), f"{args.save_checkpoint_path}/model/{epoch_i}.safetensors")
            save_file(noise_reward_model.state_dict(), f"{args.save_checkpoint_path}/model/best_train.safetensors")
        torch.cuda.empty_cache()

        end_time = time.time()
        elapsed_time = end_time - start_time
        f.write(f"Finish Epoch {epoch_i}, time: {elapsed_time/3600:.2f} h\n\n")


if __name__ == "__main__":
    args = parse_args()
    main(args)