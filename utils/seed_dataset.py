import torch
from torch.utils.data import Dataset

class GeneralSeedDataset(Dataset):
    def __init__(self, seed_list, prompt_list, pipeline, device, h, w, num_channels=4, torch_dtype=torch.bfloat16, with_multi_prompts=False):

        self.seed_list = seed_list
        latents_list = []
        for seed in self.seed_list:
            generator = torch.Generator().manual_seed(seed)
            latent = torch.randn((1, num_channels, h, w), dtype=torch_dtype, generator=generator)
            latents_list.append(latent)
        self.latents = torch.cat(latents_list)

        self.prompt_list = prompt_list

        text_embed_list = []
        for prompt in self.prompt_list:
            (
                prompt_embeds,
                negative_prompt_embeds,
                pooled_prompt_embeds,
                negative_pooled_prompt_embeds,
            ) = pipeline.encode_prompt(
                prompt=prompt,
                device=device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=True
            )
            text_embed_list.append(prompt_embeds)
        self.text_embeds = torch.cat(text_embed_list).detach()

        self.with_multi_prompts = with_multi_prompts

    def __len__(self):
        return len(self.prompt_list) * len(self.seed_list)

    def __getitem__(self, index):

        latent_index = index % len(self.seed_list)
        text_embed_index = index // len(self.seed_list)

        example = {}

        prompt = self.prompt_list[text_embed_index]
        example["prompt"] = prompt
        example["latents"] = self.latents[latent_index].unsqueeze(0)
        example["text_embed"] = self.text_embeds[text_embed_index].unsqueeze(0)
        example["seed_in_generator"] = self.seed_list[latent_index]

        if self.with_multi_prompts:
            example["text_embed_index"] = text_embed_index

        return example




def collate_fn(examples, with_multi_prompts=False):

    latents = [example["latents"] for example in examples] # (1, C, H, W)
    latents = torch.cat(latents, dim=0)
    text_embed = [example["text_embed"] for example in examples]
    text_embed = torch.cat(text_embed, dim=0)
    prompt = [example["prompt"] for example in examples]
    seed_in_generator = [example["seed_in_generator"] for example in examples]

    batch = {
        "latents": latents,
        "text_embed": text_embed,
        "prompt": prompt,
        "seed_in_generator": seed_in_generator
    }

    if with_multi_prompts:
        text_embed_index = [example["text_embed_index"] for example in examples]
        batch["text_embed_index"] = text_embed_index

    return batch
