import torch.nn as nn

from models.InfoMixer import InfoConditioner
from models.MoE import SparseMoE, UNetRefiner


class NoiseProjector(nn.Module):
    def __init__(self, 
                 h=128,
                 w=128,
                 noise_channels=4, 
                 base_channels=64,
                 out_channels=64,
                 text_embed_dim=2048,
                 residual_ratio=0.1,
                 num_experts=8,
                 top_k=2):
        super().__init__()

        self.central_latent_channels = out_channels
        self.noise_channels = noise_channels
        self.h = h
        self.w = w

        self.info_conditioner = InfoConditioner(noise_channels, base_channels, out_channels, text_embed_dim)
        self.moe = SparseMoE(out_channels, num_experts, top_k=top_k)
        self.vit_refiner = UNetRefiner(in_dim=self.central_latent_channels, out_dim=noise_channels)

        self.residual_ratio = residual_ratio

        self.initialize_weights()

    def initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.kaiming_normal_(m.weight, a=0.2, mode='fan_in') # original 0.2
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)

    def forward(self, latent, text_embedding):
        batch_size = latent.shape[0]

        mix_latents = self.info_conditioner(latent, text_embedding)
        mix_latents = mix_latents.permute(0, 2, 3, 1).reshape(batch_size, -1, self.central_latent_channels)

        moe_projected_latents = self.moe(mix_latents)

        refined_projected_latents = self.vit_refiner(moe_projected_latents)
        refined_projected_latents = refined_projected_latents.reshape(batch_size, self.h, self.w, self.noise_channels)
        refined_projected_latents = refined_projected_latents.permute(0, 3, 1, 2)

        return refined_projected_latents


