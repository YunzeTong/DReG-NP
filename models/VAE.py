import torch
import torch.nn as nn


class VAE_tail(nn.Module):
    def __init__(self, channels=4):
        super().__init__()
        self.mu_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.logvar_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        mu = self.mu_conv(x)                      # (B, C, H, W)
        logvar = self.logvar_conv(x)              # (B, C, H, W)
        std = torch.exp(0.5 * logvar)

        return mu, std, logvar


class VAE_decoder(nn.Module):
    def __init__(self, channels=4):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        )

    def forward(self, z):
        out = self.decoder(z)
        return out