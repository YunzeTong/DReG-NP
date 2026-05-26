import torch.nn as nn
from models.InfoMixer import InfoConditioner
from models.MoE import SparseMoE, UNetRefiner

class RewardTail(nn.Module):
    def __init__(self, in_dim, noise_channels, h=64, w=64, num_layers=4):
        super().__init__()
        self.unet_refiner = UNetRefiner(in_dim, out_dim=noise_channels, num_layers=num_layers)

        self.flatten = nn.Flatten()
        flattened_size = noise_channels * h * w
        self.final_projector = nn.ModuleList([
            nn.Linear(flattened_size, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 11)
        ])

    def forward(self, x):
        x = self.unet_refiner(x)
        x = self.flatten(x)
        for layer in self.final_projector:
            x = layer(x)
        logits = x

        return logits

class NoiseRewardModel(nn.Module):
    def __init__(self, 
                 h=128,
                 w=128,
                 noise_channels=4, 
                 base_channels=64,
                 out_channels=64,
                 text_embed_dim=2048,
                 num_experts=8,
                 top_k=2,
                 num_layers_in_final_projection=4):
        super().__init__()

        self.central_latent_channels = out_channels
        self.noise_channels = noise_channels
        self.h = h
        self.w = w

        self.info_conditioner = InfoConditioner(noise_channels, base_channels, out_channels, text_embed_dim)
        self.moe = SparseMoE(out_channels, num_experts, top_k=top_k)

        self.projection_layer = RewardTail(self.central_latent_channels, noise_channels=noise_channels, h=h, w=w, num_layers=num_layers_in_final_projection)

        self.initialize_weights()

    def initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2, mode='fan_in')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)

    def forward(self, latent, text_embedding):
        batch_size = latent.shape[0]

        mix_latents = self.info_conditioner(latent, text_embedding)
        mix_latents = mix_latents.permute(0, 2, 3, 1).reshape(batch_size, -1, self.central_latent_channels)

        moe_projected_latents = self.moe(mix_latents)
        
        logits = self.projection_layer(moe_projected_latents)

        return logits
