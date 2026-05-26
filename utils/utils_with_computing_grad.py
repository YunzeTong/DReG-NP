import torch
from diffusers.utils.torch_utils import randn_tensor
from diffusers.models.attention_processor import (
    AttnProcessor2_0,
    FusedAttnProcessor2_0,
    XFormersAttnProcessor,
)

def encode_prompt_in_XL(
    prompt,
    prompt_2,

    tokenizer,
    tokenizer_2,
    text_encoder,
    text_encoder_2,
    device,
    clip_skip=None,
    num_images_per_prompt=1,
        batch_size=1
):
    device = torch.device(device)
    tokenizers = [tokenizer, tokenizer_2]
    text_encoders = [text_encoder, text_encoder_2]

    prompt_2 = prompt_2 or prompt
    prompts = [prompt, prompt_2]

    prompt_embeds_list = []
    for prompt, tokenizer, text_encoder in zip(prompts, tokenizers, text_encoders):
        
        text_inputs = tokenizer(
            prompt,
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )

        text_input_ids = text_inputs.input_ids

        prompt_embeds = text_encoder(text_input_ids.to(device), output_hidden_states=True)

        pooled_prompt_embeds = prompt_embeds[0]
        if clip_skip is None:
            prompt_embeds = prompt_embeds.hidden_states[-2]
        else:
            # "2" because SDXL always indexes from the penultimate layer.
            prompt_embeds = prompt_embeds.hidden_states[-(clip_skip + 2)]

        prompt_embeds_list.append(prompt_embeds)
    prompt_embeds = torch.concat(prompt_embeds_list, dim=-1)

    uncond_tokens = ["", ""]
    negative_prompt_embeds_list = []
    for negative_prompt, tokenizer, text_encoder in zip(uncond_tokens, tokenizers, text_encoders):

        max_length = prompt_embeds.shape[1]
        uncond_input = tokenizer(
            negative_prompt,
            padding="max_length",
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
        )

        negative_prompt_embeds = text_encoder(
            uncond_input.input_ids.to(device),
            output_hidden_states=True,
        )

        negative_pooled_prompt_embeds = negative_prompt_embeds[0]
        negative_prompt_embeds = negative_prompt_embeds.hidden_states[-2]

        negative_prompt_embeds_list.append(negative_prompt_embeds)

    negative_prompt_embeds = torch.concat(negative_prompt_embeds_list, dim=-1)

    prompt_embeds = prompt_embeds.to(dtype=text_encoder_2.dtype, device=device)

    bs_embed, seq_len, _ = prompt_embeds.shape

    prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
    prompt_embeds = prompt_embeds.view(bs_embed * num_images_per_prompt, seq_len, -1)

    seq_len = negative_prompt_embeds.shape[1]

    negative_prompt_embeds = negative_prompt_embeds.to(dtype=text_encoder_2.dtype, device=device)

    negative_prompt_embeds = negative_prompt_embeds.repeat(1, num_images_per_prompt, 1)
    negative_prompt_embeds = negative_prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

    pooled_prompt_embeds = pooled_prompt_embeds.repeat(1, num_images_per_prompt).view(
        bs_embed * num_images_per_prompt, -1
    )

    negative_pooled_prompt_embeds = negative_pooled_prompt_embeds.repeat(1, num_images_per_prompt).view(
        bs_embed * num_images_per_prompt, -1
    )
    return prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds, negative_pooled_prompt_embeds

def prepare_latents(
    batch_size, 
    num_channels_latents, 
    height, 
    width, 
    dtype, 
    device, 
    generator, 
    vae_scale_factor,
    init_noise_sigma,
    latents=None
):
    if latents is None:
        shape = (
            batch_size,
            num_channels_latents,
            int(height) // vae_scale_factor,
            int(width) // vae_scale_factor,
        )
        latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)

    latents = latents * init_noise_sigma
    return latents

def _get_add_time_ids(
    original_size, crops_coords_top_left, target_size, dtype, unet, text_encoder_projection_dim=None
):
    add_time_ids = list(original_size + crops_coords_top_left + target_size)

    passed_add_embed_dim = (
        unet.config.addition_time_embed_dim * len(add_time_ids) + text_encoder_projection_dim
    )
    expected_add_embed_dim = unet.add_embedding.linear_1.in_features

    if expected_add_embed_dim != passed_add_embed_dim:
        raise ValueError(
            f"Model expects an added time embedding vector of length {expected_add_embed_dim}, but a vector of {passed_add_embed_dim} was created. The model has an incorrect config. Please check `unet.config.time_embedding_type` and `text_encoder_2.config.projection_dim`."
        )

    add_time_ids = torch.tensor([add_time_ids], dtype=dtype)
    return add_time_ids

def upcast_vae(vae):
    dtype = vae.dtype
    vae.to(dtype=torch.float32)
    use_torch_2_0_or_xformers = isinstance(
        vae.decoder.mid_block.attentions[0].processor,
        (
            AttnProcessor2_0,
            XFormersAttnProcessor,
            FusedAttnProcessor2_0,
        ),
    )
    # if xformers or torch_2_0 is used attention block does not need
    # to be in float32 which can save lots of memory
    if use_torch_2_0_or_xformers:
        vae.post_quant_conv.to(dtype)
        vae.decoder.conv_in.to(dtype)
        vae.decoder.mid_block.to(dtype)

@torch.no_grad()
def generate_img_with_XL_no_grad(
        prompt,
        prompt_2,

        tokenizer,
        tokenizer_2,
        text_encoder,
        text_encoder_2,
        scheduler,
        unet,
        vae,

        device,
        latents,
        generator=None,
        clip_skip=None,
        num_images_per_prompt=1,
        batch_size=1,
        height=1024,
        width=1024,

        num_inference_steps=40,
        guidance_scale=5.0
):
    device = torch.device(device)
    
    (
        prompt_embeds, 
        negative_prompt_embeds, 
        pooled_prompt_embeds, 
        negative_pooled_prompt_embeds
    ) = encode_prompt_in_XL(
        prompt,
        prompt_2,
        tokenizer,
        tokenizer_2,
        text_encoder,
        text_encoder_2,
        device,
        clip_skip,
        num_images_per_prompt,
        batch_size
    )

    # 4
    scheduler.set_timesteps(num_inference_steps, device=device)
    timesteps = scheduler.timesteps

    # 5 in pipeline
    num_channels_latents = unet.config.in_channels
    init_noise_sigma = scheduler.init_noise_sigma
    latents = prepare_latents(
        batch_size * num_images_per_prompt,
        num_channels_latents,
        height,
        width,
        prompt_embeds.dtype,
        device,
        generator,
        2 ** (len(vae.config.block_out_channels) - 1),
        init_noise_sigma,
        latents,
    )
    latents_without_grad = latents.clone().detach()
    noise_list = []
    all_latents = [latents_without_grad]


    # 7. Prepare added time ids & embeddings
    add_text_embeds = pooled_prompt_embeds
    text_encoder_projection_dim = text_encoder_2.config.projection_dim

    add_time_ids = _get_add_time_ids(
        original_size=(height, width),
        crops_coords_top_left=(0, 0),
        target_size=(height, width),
        dtype=prompt_embeds.dtype,
        unet=unet,
        text_encoder_projection_dim=text_encoder_projection_dim,
    )
    negative_add_time_ids = add_time_ids

    prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
    add_text_embeds = torch.cat([negative_pooled_prompt_embeds, add_text_embeds], dim=0)
    add_time_ids = torch.cat([negative_add_time_ids, add_time_ids], dim=0)

    prompt_embeds = prompt_embeds.to(device)
    add_text_embeds = add_text_embeds.to(device)
    add_time_ids = add_time_ids.to(device).repeat(batch_size * num_images_per_prompt, 1)

    # 8. Denoising loop
    num_warmup_steps = max(len(timesteps) - num_inference_steps * scheduler.order, 0)

    # 8.1 Apply denoising_end
    # default denoising_end is None

    # 9. Optionally get Guidance Scale Embedding
    timestep_cond = None
    if unet.config.time_cond_proj_dim is not None:
        assert False, "add logic"

    _num_timesteps = len(timesteps)

    for i, t in enumerate(timesteps):
        
        # expand the latents if we are doing classifier free guidance
        latent_model_input = torch.cat([latents] * 2)

        latent_model_input = scheduler.scale_model_input(latent_model_input, t)

        # predict the noise residual
        added_cond_kwargs = {"text_embeds": add_text_embeds, "time_ids": add_time_ids}
        noise_pred = unet(
            latent_model_input,
            t,
            encoder_hidden_states=prompt_embeds,
            timestep_cond=timestep_cond,
            cross_attention_kwargs=None,
            added_cond_kwargs=added_cond_kwargs,
            return_dict=False,
        )[0]

        # perform guidance
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
        noise_list.append(noise_pred.detach())

        # compute the previous noisy sample x_t -> x_t-1
        latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0] # ignore **extra_step_kwargs,
        all_latents.append(latents.clone().detach())
    

    # make sure the VAE is in float32 mode, as it overflows in float16
    needs_upcasting = vae.dtype == torch.float16 and vae.config.force_upcast
    # print("check whether needs upcasting", needs_upcasting) # Result: False

    if needs_upcasting:
        upcast_vae(vae)
        latents = latents.to(next(iter(vae.post_quant_conv.parameters())).dtype)
    elif latents.dtype != vae.dtype:
        if torch.backends.mps.is_available():
            # some platforms (eg. apple mps) misbehave due to a pytorch bug: https://github.com/pytorch/pytorch/pull/99272
            vae = vae.to(latents.dtype)
        else:
            vae = vae.to(latents.dtype) # compensate for vae's type transfer in latent2img_with_XL

    # unscale/denormalize the latents
    # denormalize with the mean and std if available and not None
    has_latents_mean = hasattr(vae.config, "latents_mean") and vae.config.latents_mean is not None
    has_latents_std = hasattr(vae.config, "latents_std") and vae.config.latents_std is not None
    if has_latents_mean and has_latents_std:
        latents_mean = (
            torch.tensor(vae.config.latents_mean).view(1, 4, 1, 1).to(latents.device, latents.dtype)
        )
        latents_std = (
            torch.tensor(vae.config.latents_std).view(1, 4, 1, 1).to(latents.device, latents.dtype)
        )
        latents = latents * latents_std / vae.config.scaling_factor + latents_mean
    else:
        latents = latents / vae.config.scaling_factor
    image = vae.decode(latents, return_dict=False)[0]

    # cast back to fp16 if needed
    if needs_upcasting:
        vae.to(dtype=torch.float16)

    image = image * 0.5 + 0.5
    image = image.clamp(0, 1)
    # ideally same as:
    # image = image_processor.postprocess(image, output_type="pt")

    return image

def reverse_with_XL(latent, noise_list, scheduler, device, num_inference_steps=40):

    init_noise_sigma = scheduler.init_noise_sigma
    latent = latent * init_noise_sigma
    
    scheduler.set_timesteps(num_inference_steps, device=device)
    for i, t in enumerate(scheduler.timesteps):
        noise = noise_list[i]
        latent = scheduler.step(noise, t, latent, return_dict=False)[0]
    return latent
