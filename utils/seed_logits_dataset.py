import torch
from torch.utils.data import Dataset
import json
import os
import random


class SeedwithLogitsDataset_MultiPrompts(Dataset):
    def __init__(self, path2logits, seed_list, prompt_list, pipeline, device, 
                filtered_token_list,
                provide_pair_latents=True, num_channels=4, h=64, w=64, torch_dtype=torch.bfloat16):

        self.path2logits = path2logits
        self.seed_list = seed_list
        self.prompt_list = prompt_list

        self.pipeline = pipeline
        self.device = device
        self.num_channels = num_channels
        self.h, self.w = h, w
        self.torch_dtype = torch_dtype

        self.providing_pair_latents = provide_pair_latents

        self.candidate_samples = []

        num_selected_files = 0
        num_samples_per_prompt = torch.zeros(len(prompt_list))
        for fname in os.listdir(path2logits):

            # if not pair latents, neglect refined samples
            if ("refined" in fname) and (provide_pair_latents == False):
                continue

            # Parse: "0s_0p_original.json"
            seed_str, prompt_idx_str, indicator_str = fname[:-5].split('_')
            seed = int(seed_str[:-1])         # remove trailing 's'

            if seed not in self.seed_list:
                continue

            prompt_idx = int(prompt_idx_str[:-1])  # remove trailing 'p'

            json_path = os.path.join(path2logits, fname)
            with open(json_path, 'r', encoding="utf-8") as f:
                token_logits = json.load(f)
                tokens = list(token_logits.keys())

            for token in tokens:
                if (not is_filtered_token(token)) and (token not in filtered_token_list):
                    self.candidate_samples.append({
                        'json_path': json_path,
                        'seed': seed,
                        'prompt_idx': prompt_idx,
                        'token': token
                    })
                    num_samples_per_prompt[prompt_idx] += 1
            num_selected_files += 1
        print(f"finish loading, {num_selected_files} files used")
        print(f"-------------------")
        print(f"check number of loaded sample for each prompt: {num_samples_per_prompt}")
        print(f"-------------------")

        text_embed_list = []
        for prompt in self.prompt_list:
            text_embed, _, _, _ = pipeline.encode_prompt(
                prompt=prompt,
                device=device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=True
            )
            text_embed_list.append(text_embed)
        self.text_embeds = torch.cat(text_embed_list).detach()


    def __len__(self):
        return len(self.candidate_samples)

    def __getitem__(self, index):

        prompt = self.prompt_list[ self.candidate_samples[index]['prompt_idx'] ]
        seed_in_generator = self.candidate_samples[index]['seed']
        generator = torch.Generator().manual_seed(seed_in_generator)
        latents = torch.randn((1, self.num_channels, self.h, self.w), dtype=self.torch_dtype, generator=generator)

        text_embed = self.text_embeds[self.candidate_samples[index]['prompt_idx']].unsqueeze(0)

        token_str = self.candidate_samples[index]['token']
        token_embeds, _, _, _ = self.pipeline.encode_prompt(
            prompt=token_str,
            device=self.device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=True
        )
        token_embeds = token_embeds.detach()

        example = {}

        example["prompt"] = prompt
        example["seed_in_generator"] = seed_in_generator
        example["latents"] = latents
        
        example["text_embed"] = text_embed
        example["token_str"] = token_str
        example["token_embed"] = token_embeds

        with open(self.candidate_samples[index]["json_path"], 'r', encoding="utf-8") as f:
            logits_map = json.load(f)

        try:
            example["token_logit"] = torch.tensor(logits_map[token_str], dtype=self.torch_dtype).reshape(-1).unsqueeze(0)
        except:
            print(logits_map)
            print(seed_in_generator, prompt)

        return example


class ValSeedwithLogitsDataset_MultiPrompts(Dataset):
    def __init__(self, path2logits, seed_list, prompt_list, pipeline, device, num_channels=4, h=64, w=64, torch_dtype=torch.bfloat16):

        self.path2logits = path2logits
        self.seed_list = seed_list
        self.prompt_list = prompt_list

        self.pipeline = pipeline
        self.device = device
        self.num_channels = num_channels
        self.h, self.w = h, w
        self.torch_dtype = torch_dtype

        self.candidate_samples = []

        num_selected_files = 0

        for seed in seed_list:
            for prompt_idx in range(len(self.prompt_list)):

                fname = f"{seed}s_{prompt_idx}p_original.json"
                json_path = os.path.join(path2logits, fname)
                self.candidate_samples.append({
                    'json_path': json_path,
                    'seed': seed,
                    'prompt_idx': prompt_idx,
                    'token': "None"
                })
                num_selected_files += 1

        print(f"finish loading, {len(self.candidate_samples)} files used")

        text_embed_list = []
        for prompt in self.prompt_list:
            text_embed, _, _, _ = pipeline.encode_prompt(
                prompt=prompt,
                device=device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=True
            )
            text_embed_list.append(text_embed)
        self.text_embeds = torch.cat(text_embed_list).detach()


    def __len__(self):
        return len(self.candidate_samples)

    def __getitem__(self, index):

        prompt = self.prompt_list[ self.candidate_samples[index]['prompt_idx'] ]
        seed_in_generator = self.candidate_samples[index]['seed']
        generator = torch.Generator().manual_seed(seed_in_generator)
        latents = torch.randn((1, self.num_channels, self.h, self.w), dtype=self.torch_dtype, generator=generator)

        text_embed = self.text_embeds[self.candidate_samples[index]['prompt_idx']].unsqueeze(0)

        token_str = "None"
        token_embeds = torch.zeros_like(text_embed)

        example = {}

        example["prompt"] = prompt
        example["seed_in_generator"] = seed_in_generator
        example["latents"] = latents
        
        example["text_embed"] = text_embed
        example["token_str"] = token_str
        example["token_embed"] = token_embeds

        try:
            example["token_logit"] = torch.zeros((10,), dtype=self.torch_dtype).reshape(-1).unsqueeze(0)
        except:
            print(seed_in_generator, prompt)

        return example


class SeedDataset_MultiPrompts(Dataset):
    def __init__(self, path2logits, seed_list, prompt_list, pipeline, device, num_channels=4, h=64, w=64, torch_dtype=torch.bfloat16, shuffle=True):

        self.path2logits = path2logits
        self.seed_list = seed_list
        self.prompt_list = prompt_list

        self.pipeline = pipeline
        self.device = device
        self.num_channels = num_channels
        self.h, self.w = h, w
        self.torch_dtype = torch_dtype

        self.candidate_samples = []

        for seed in seed_list:
            for prompt_idx in range(len(prompt_list)):
                self.candidate_samples.append({
                    'seed': seed,
                    'prompt_idx': prompt_idx
                })

        print(f"finish loading, {len(self.candidate_samples)} files used")
        if shuffle:
            random.shuffle(self.candidate_samples)

        text_embed_list = []
        for prompt in self.prompt_list:
            text_embed, _, _, _ = pipeline.encode_prompt(
                prompt=prompt,
                device=device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=True
            )
            text_embed_list.append(text_embed)
        self.text_embeds = torch.cat(text_embed_list).detach()


    def __len__(self):
        return len(self.candidate_samples)

    def __getitem__(self, index):

        prompt = self.prompt_list[ self.candidate_samples[index]['prompt_idx'] ]
        seed_in_generator = self.candidate_samples[index]['seed']
        generator = torch.Generator().manual_seed(seed_in_generator)
        latents = torch.randn((1, self.num_channels, self.h, self.w), dtype=self.torch_dtype, generator=generator)

        text_embed = self.text_embeds[self.candidate_samples[index]['prompt_idx']].unsqueeze(0)

        example = {}

        example["prompt"] = prompt
        example["seed_in_generator"] = seed_in_generator
        example["latents"] = latents
        example["text_embed"] = text_embed

        return example


def is_filtered_token(token):
    stop_words = ["and", "the", "with", "of", "to"] 
    if token.lower() not in stop_words:
        return False
    else:
        return True

def only_prompt_collate_fn(examples):
    prompt = [example["prompt"] for example in examples]
    latents = [example["latents"] for example in examples] # (1, C, H, W)
    latents = torch.cat(latents, dim=0)
    seed_in_generator = [example["seed_in_generator"] for example in examples]

    text_embed = [example["text_embed"] for example in examples] # (1, 77, 2048)
    text_embed = torch.cat(text_embed, dim=0)

    batch = {
        "prompt": prompt,
        "latents": latents,
        "seed_in_generator": seed_in_generator,
        "text_embed": text_embed
    }

    return batch

def collate_fn(examples):
    prompt = [example["prompt"] for example in examples]
    latents = [example["latents"] for example in examples] # (1, C, H, W)
    latents = torch.cat(latents, dim=0)
    seed_in_generator = [example["seed_in_generator"] for example in examples]
    
    token_embed = [example["token_embed"] for example in examples] # (1, 77, 2048)
    token_embed = torch.cat(token_embed, dim=0)
    token_str = [example["token_str"] for example in examples]
    
    token_logit = [example["token_logit"] for example in examples]
    token_logit = torch.cat(token_logit, dim=0)

    text_embed = [example["text_embed"] for example in examples] # (1, 77, 2048)
    text_embed = torch.cat(text_embed, dim=0)

    batch = {
        "prompt": prompt,
        "latents": latents,
        "seed_in_generator": seed_in_generator,
        "token_embed": token_embed,
        "token_str": token_str,
        "token_logit": token_logit,
        "text_embed": text_embed,
    }

    return batch

