import torch
import torch.nn as nn
from diffusers.models.normalization import RMSNorm


class Attention(nn.Module):
    def __init__(self,
                 query_dim,
                 embed_dim,
                 single_head_attn_dim=64,
                 num_heads=8,
                 use_bias=False,
                 qk_norm="rms_norm",
                 eps=1e-5,
                 pre_only=False,
                 out_bias=True,
                 dropout=0.0,
                 out_dim=None
               ):
        """
        query_dim: Channel
        embed_dim: text embedding's dimension (2048)
        """
        super().__init__()

        self.query_dim = query_dim

        self.attn_dim = single_head_attn_dim * num_heads
        self.single_head_attn_dim = single_head_attn_dim
        self.num_heads = num_heads
        self.scale = single_head_attn_dim ** -0.5

        self.pre_only = pre_only
        self.out_dim = out_dim if out_dim is not None else query_dim

        self.to_q = nn.Linear(query_dim, self.attn_dim, use_bias)
        self.to_k = nn.Linear(embed_dim, self.attn_dim, use_bias)
        self.to_v = nn.Linear(embed_dim, self.attn_dim, use_bias)

        self.qk_norm = qk_norm

        if qk_norm is None:
            self.norm_q = None
            self.norm_k = None
        elif qk_norm == "layer_norm":
            self.norm_q = nn.LayerNorm(single_head_attn_dim, eps=eps)
            self.norm_k = nn.LayerNorm(single_head_attn_dim, eps=eps)
        elif qk_norm == "rms_norm":
            self.norm_q = RMSNorm(single_head_attn_dim, eps=eps)
            self.norm_k = RMSNorm(single_head_attn_dim, eps=eps)
        else:
            raise ValueError(f"unknown qk_norm: {qk_norm}. Should be None or 'layer_norm'")

        if not self.pre_only:
            self.to_out = nn.ModuleList([])
            self.to_out.append(nn.Linear(self.attn_dim, self.out_dim, bias=out_bias))
            self.to_out.append(nn.Dropout(dropout))


    def forward(self, latents, text_embedding):
        """
        input:
        - q's source: latents: (B, HW, C)
        - kv's source: text_embedding: (B, L, embed_dim)

        output:
        - (B, HW, out_dim)
        """
        B, L, embed_dim = text_embedding.shape
        B, HW, C = latents.shape

        query = self.to_q(latents).reshape(B, HW, self.num_heads, self.single_head_attn_dim)

        key = self.to_k(text_embedding).reshape(B, L, self.num_heads, self.single_head_attn_dim)
        value = self.to_v(text_embedding).reshape(B, L, self.num_heads, self.single_head_attn_dim)

        if self.qk_norm is not None:
            query = self.norm_q(query)
            key = self.norm_k(key)

        query = query.permute(0, 2, 1, 3).reshape(B*self.num_heads, HW, self.single_head_attn_dim)
        key = key.permute(0, 2, 1, 3).reshape(B*self.num_heads, L, self.single_head_attn_dim)
        value = value.permute(0, 2, 1, 3).reshape(B*self.num_heads, L, self.single_head_attn_dim)

        query = query * self.scale
        attn_probs = torch.bmm(query, key.transpose(-2, -1))
        attn_probs = torch.softmax(attn_probs, dim=-1) # (B*num_heads, HW, L)

        hidden_states = attn_probs @ value # (B*num_heads, HW, single_head_attn_dim)
        hidden_states = hidden_states.reshape(B, self.num_heads, HW, self.single_head_attn_dim)
        hidden_states = hidden_states.permute(0, 2, 1, 3).reshape(B, HW, -1)

        if not self.pre_only:
            # linear proj
            hidden_states = self.to_out[0](hidden_states)
            # dropout
            hidden_states = self.to_out[1](hidden_states)

        return hidden_states


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, text_embed_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(32, out_channels)
        self.act = nn.LeakyReLU(0.2)

        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, out_channels)

        # cross-attention block:
        self.cross_attn = Attention(out_channels, text_embed_dim)

        # residual block:
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()

        self.out_channels = out_channels

    def forward(self, x, text_embedding):
        residual = x
        residual = self.shortcut(residual)

        x = self.act(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))

        x = x.reshape(residual.shape[0], self.out_channels, -1).permute(0, 2, 1)
        x = self.cross_attn(x, text_embedding)

        x = x.permute(0, 2, 1).reshape(residual.shape) # (B, HW, self.out_channels) -> (B, self.out_channels, H, W)

        return self.act(x + residual)


class InfoConditioner(nn.Module):
    def __init__(self,
                 in_channels=4,
                 base_channels=64,
                 out_channels=4,
                 text_embed_dim=2048):
        super().__init__()

        self.in_conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.enc1 = ResBlock(in_channels=base_channels, out_channels=base_channels*2, text_embed_dim=text_embed_dim)
        self.enc2 = ResBlock(in_channels=base_channels*2, out_channels=base_channels*4, text_embed_dim=text_embed_dim)
        self.enc3 = ResBlock(base_channels*4, base_channels*8, text_embed_dim=text_embed_dim) 

        self.dec3 = ResBlock(base_channels*8, base_channels*4, text_embed_dim=text_embed_dim)
        self.dec2 = ResBlock(base_channels*4, base_channels*2, text_embed_dim=text_embed_dim)
        self.dec1 = ResBlock(base_channels*2, base_channels, text_embed_dim=text_embed_dim)

        self.out_conv = nn.Conv2d(base_channels, out_channels=out_channels, kernel_size=3, padding=1)
    
    def forward(self, input_latent, text_embedding):

        assert input_latent.isnan().any() is not False
        assert text_embedding.isnan().any() is not False
        assert input_latent.isinf().any() is not False
        assert text_embedding.isinf().any() is not False

        latent = self.in_conv(input_latent)

        if latent.isnan().any():
            assert False, f"STOP, in_conv's weight: {self.in_conv}"

        latent = self.enc1(latent, text_embedding)
        latent = self.enc2(latent, text_embedding)
        latent = self.enc3(latent, text_embedding)
        latent = self.dec3(latent, text_embedding)
        latent = self.dec2(latent, text_embedding)
        latent = self.dec1(latent, text_embedding)

        latent = self.out_conv(latent)
        return latent

if __name__ == "__main__":
    model = InfoConditioner()

    latent = torch.randn((1, 4, 128, 128))
    text_embedding = torch.randn((1, 77, 2048))
    result = model(latent, text_embedding)
    print(result[:, :, 0, 0])