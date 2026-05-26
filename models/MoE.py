import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init



class NoisyTopkRouter(nn.Module):
    def __init__(self, n_embed, num_experts, top_k):
        super(NoisyTopkRouter, self).__init__()
        self.top_k = top_k
        self.topkroute_linear = nn.Linear(n_embed, num_experts)
    
    def forward(self, mh_output):
        logits = self.topkroute_linear(mh_output)
        top_k_logits, indices = logits.topk(self.top_k, dim=-1) 
        
        zeros = torch.full_like(logits, float('-inf'))
        sparse_logits = zeros.scatter(-1, indices, top_k_logits) # only choose and keep topK choices' value, other set to -inf to avoid the probability calculation during softmax
        router_output = F.softmax(sparse_logits, dim=-1)
        return router_output, indices
    


class Expert(nn.Module):
    """
    input: (num_selected_tokens, embed_dim)
    output: (num_selected_tokens, embed_dim)
    """
    def __init__(self, embed_dim, base_dim=128, use_shortcut=True): 
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(embed_dim, base_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(base_dim, 2*base_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(2*base_dim, 4*base_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(4*base_dim, 2*base_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(2*base_dim, embed_dim)
        )
        self.use_shortcut = use_shortcut

    def forward(self, latent):
        if self.use_shortcut:
            return self.model(latent) + latent
        else:
            return self.model(latent)



class SparseMoE(nn.Module):
    def __init__(self, n_embed, num_experts, top_k):
        super(SparseMoE, self).__init__()
        self.router = NoisyTopkRouter(n_embed, num_experts, top_k)
        self.experts = nn.ModuleList([Expert(n_embed) for _ in range(num_experts)])
        self.top_k = top_k

    def forward(self, x):
        gating_output, indices = self.router(x) # gating_output: (B, seq_len, num_experts); indices: (B, seq_len, num_topK)
        final_output = torch.zeros_like(x)

        flat_x = x.view(-1, x.size(-1))
        flat_gating_output = gating_output.view(-1, gating_output.size(-1))

        for i, expert in enumerate(self.experts):
            expert_mask = (indices == i).any(dim=-1) # (B, seq_len)
            flat_mask = expert_mask.view(-1)
            if flat_mask.any():
                expert_input = flat_x[flat_mask]
                expert_output = expert(expert_input)

                gating_scores = flat_gating_output[flat_mask, i].unsqueeze(1)
                weighted_output = expert_output * gating_scores

                final_output[expert_mask] += weighted_output.squeeze(1)

        return final_output


class ViTRefiner(nn.Module):
    def __init__(self, num_tokens, in_dim=64, out_dim=4, num_heads=16, num_layers=4):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, num_tokens, in_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=in_dim, nhead=num_heads, dim_feedforward=in_dim*2
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        self.linear_proj = nn.Linear(in_dim, out_dim)

    def forward(self, tokens):  # tokens: (B, num_tokens, in_dim)
        tokens = tokens + self.pos_embed
        refined_tokens = self.transformer_encoder(tokens)
        compressed_tokens = self.linear_proj(refined_tokens)
        return compressed_tokens  # (B, num_tokens, out_dim)


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, mid_channels),
            nn.LeakyReLU(0.2),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(32, out_channels),
            nn.LeakyReLU(0.2)
        )

        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        return self.double_conv(x) + self.shortcut(x)

class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            DoubleConv(in_channels, out_channels),
            nn.MaxPool2d(2)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(out_channels + out_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        x = torch.cat([x1, x2], dim=1)
        return self.conv(x)

class UNetRefiner(nn.Module):
    def __init__(self, in_dim=64, out_dim=4, num_layers=4):
        super().__init__()

        self.num_layers = num_layers

        self.inc = DoubleConv(in_dim, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)

        if num_layers == 4:
            self.down4 = Down(512, 1024)
            self.up4 = Up(1024, 512)
        
        self.up3 = Up(512, 256)
        self.up2 = Up(256, 128)
        self.up1 = Up(128, 64)
        
        self.outc = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, out_dim, kernel_size=1)
        )
        

    def forward(self, x):
        # (B, num_tokens, in_dim) -> (B, in_dim, H, W)
        B, N, C = x.shape
        H = W = int(N ** 0.5)
        x = x.permute(0, 2, 1).view(B, C, H, W)
        
        x1 = self.inc(x)       # (B, 64, 128, 128)
        x2 = self.down1(x1)    # (B, 128, 64, 64)
        x3 = self.down2(x2)    # (B, 256, 32, 32)
        x = self.down3(x3)    # (B, 512, 16, 16)

        if self.num_layers == 4:
            b = self.down4(x)    # (B, 512, 8, 8)
            x = self.up4(b, x)

        x = self.up3(x, x3)   # (B, 256, 16, 16)
        x = self.up2(x, x2)    # (B, 128, 32, 32)
        x = self.up1(x, x1)    # (B, 64, 64, 64)
        
        out = self.outc(x)     # (B, out_dim, 128, 128)
        out = out.flatten(2).permute(0, 2, 1)
        mean = torch.mean(out, dim=(1, 2), keepdim=True) 
        std = torch.std(out, dim=(1, 2), keepdim=True)
        return (out - mean) / (std + 1e-6)



def kaiming_init_weights(m):
    if isinstance (m, (nn.Linear)): 
        init.kaiming_normal_(m.weight)


if __name__ == "__main__":

    latent = torch.randn((1, 128*128, 64))
    MoE = SparseMoE(64, 4, 2)
    MoE.apply(kaiming_init_weights)
    latent = MoE(latent)
    print("after MoE", latent.shape)

    refiner = UNetRefiner()
    final = refiner(latent)
    final = final.reshape(final.shape[0], 128, 128, 4)
    print(final.shape)



