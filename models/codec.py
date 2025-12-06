import torch
import torch.nn as nn

# models/codec.py - FIXED
class FeatureCodec(nn.Module):
    def __init__(self, in_channels=128, bottleneck_channels=96):  # 32 → 96
        super().__init__()
        
        # Encoder (더 gentle하게)
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 112, 3, 1, 1, bias=False),
            nn.BatchNorm2d(112),
            nn.ReLU(inplace=True),
            nn.Conv2d(112, bottleneck_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(bottleneck_channels),
            nn.ReLU(inplace=True)
        )
        
        # Decoder (더 gentle하게)
        self.decoder = nn.Sequential(
            nn.Conv2d(bottleneck_channels, 112, 3, 1, 1, bias=False),
            nn.BatchNorm2d(112),
            nn.ReLU(inplace=True),
            nn.Conv2d(112, in_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(in_channels)
        )
    
    def encode(self, x):
        return self.encoder(x)
    
    def decode(self, z, quantize=True):
        if quantize:
            # Soft quantization (더 gentle)
            z = z + (torch.round(z) - z).detach()
        return self.decoder(z)
    
    def forward(self, x, quantize=True):
        z = self.encode(x)
        x_hat = self.decode(z, quantize)
        
        # Rate estimation
        rate = z.abs().mean()
        
        return x_hat, rate