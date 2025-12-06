# models/if_module.py - NO RESIDUAL VERSION
import torch
import torch.nn as nn

class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        return self.relu(x + self.conv(x))


class IFModule(nn.Module):
    """
    IF Module - STRICT PAPER VERSION (NO RESIDUAL)
    
    Following Omni-ICM paper exactly:
    1. NO residual connection
    2. 8× downsampling (not 4×)
    3. More ResBlocks
    """
    def __init__(self, in_channels=128, latent_channels=64):
        super().__init__()
        
        # ========== Encoder (8× downsampling) ==========
        self.encoder = nn.Sequential(
            # Initial
            nn.Conv2d(in_channels, 128, 3, 1, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # ResBlocks (많이!)
            ResBlock(128),
            ResBlock(128),
            ResBlock(128),
            
            # Downsample 1 (H/8 → H/16)
            nn.Conv2d(128, 128, 3, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            ResBlock(128),
            ResBlock(128),
            
            # Downsample 2 (H/16 → H/32)
            nn.Conv2d(128, 128, 3, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            ResBlock(128),
            
            # Downsample 3 (H/32 → H/64) - 8× total!
            nn.Conv2d(128, latent_channels, 3, 2, 1, bias=False),
            nn.BatchNorm2d(latent_channels),
            nn.ReLU(inplace=True)
        )
        
        # ========== Factorized Entropy Model ==========
        self.entropy_params = nn.Parameter(
            torch.zeros(latent_channels, 1, 1)
        )
        
        # ========== Decoder (8× upsampling) ==========
        self.decoder = nn.Sequential(
            # Upsample 1 (H/64 → H/32)
            nn.ConvTranspose2d(latent_channels, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            ResBlock(128),
            
            # Upsample 2 (H/32 → H/16)
            nn.ConvTranspose2d(128, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            ResBlock(128),
            ResBlock(128),
            
            # Upsample 3 (H/16 → H/8)
            nn.ConvTranspose2d(128, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            ResBlock(128),
            ResBlock(128),
            ResBlock(128),
            
            # Final
            nn.Conv2d(128, in_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(in_channels)
        )
        
        # NO RESIDUAL WEIGHT!
    
    def forward(self, h, training=True):
        """NO RESIDUAL - Just encode and decode"""
        # Encode
        y = self.encoder(h)
        
        # Entropy estimation
        if training:
            noise = torch.rand_like(y) - 0.5
            y_tilde = y + noise
            scales = torch.exp(self.entropy_params)
            log_probs = -0.5 * torch.log(2*3.14159*scales**2+1e-10) \
                        - 0.5 * (y_tilde**2) / (scales**2 + 1e-10)
            entropy_loss = -log_probs.mean()
        else:
            y_tilde = torch.round(y)
            entropy_loss = torch.tensor(0.0, device=h.device)
        
        # Decode (NO residual!)
        f = self.decoder(y_tilde)
        
        rate = y.abs().mean()
        
        return f, entropy_loss, rate