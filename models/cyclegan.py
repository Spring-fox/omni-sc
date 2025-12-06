import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.InstanceNorm2d(channels)
        )
    
    def forward(self, x):
        return x + self.conv(x)


class FeatureGenerator(nn.Module):
    """Generator for feature-level domain adaptation"""
    def __init__(self, channels=128, num_blocks=4):
        super().__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, channels*2, 3, 2, 1),
            nn.InstanceNorm2d(channels*2),
            nn.ReLU(inplace=True)
        )
        
        # Residual blocks
        blocks = []
        for _ in range(num_blocks):
            blocks.append(ResidualBlock(channels*2))
        self.resblocks = nn.Sequential(*blocks)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(channels*2, channels, 4, 2, 1),
            nn.InstanceNorm2d(channels),
            nn.Tanh()
        )
    
    def forward(self, x):
        x = self.encoder(x)
        x = self.resblocks(x)
        x = self.decoder(x)
        return x


class FeatureDiscriminator(nn.Module):
    """PatchGAN discriminator for features"""
    def __init__(self, channels=128):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(channels, 256, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(256, 512, 4, 2, 1),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(512, 1, 4, 1, 1)
        )
    
    def forward(self, x):
        return self.model(x)


class CycleGAN(nn.Module):
    """Complete CycleGAN for domain adaptation"""
    def __init__(self, channels=128):
        super().__init__()
        self.G_AB = FeatureGenerator(channels)
        self.G_BA = FeatureGenerator(channels)
        self.D_A = FeatureDiscriminator(channels)
        self.D_B = FeatureDiscriminator(channels)