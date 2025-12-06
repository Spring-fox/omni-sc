import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import io

class JPEGBaseline(nn.Module):
    """JPEG compression baseline"""
    def __init__(self, quality=50):
        super().__init__()
        self.quality = quality
    
    def compress_decompress(self, images):
        """Simulate JPEG compression"""
        batch_size = images.size(0)
        compressed = []
        
        for i in range(batch_size):
            img = images[i]
            # Convert to PIL
            img_pil = transforms.ToPILImage()(img.cpu())
            
            # JPEG compress
            buffer = io.BytesIO()
            img_pil.save(buffer, format='JPEG', quality=self.quality)
            buffer.seek(0)
            
            # Decompress
            img_compressed = Image.open(buffer)
            img_tensor = transforms.ToTensor()(img_compressed)
            compressed.append(img_tensor)
        
        return torch.stack(compressed).to(images.device)


class BallePlusBaseline(nn.Module):
    """Learned compression baseline (simplified Ballé 2018)"""
    def __init__(self, bottleneck_channels=64):
        super().__init__()
        
        # Analysis transform
        self.analysis = nn.Sequential(
            nn.Conv2d(3, 128, 5, 2, 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 5, 2, 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 5, 2, 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, bottleneck_channels, 5, 2, 2)
        )
        
        # Synthesis transform
        self.synthesis = nn.Sequential(
            nn.ConvTranspose2d(bottleneck_channels, 128, 5, 2, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 128, 5, 2, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 128, 5, 2, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 3, 5, 2, 2, 1)
        )
    
    def forward(self, x, quantize=True):
        z = self.analysis(x)
        if quantize:
            z = torch.round(z)
        x_hat = self.synthesis(z)
        
        # Estimate rate
        rate = z.abs().mean()
        
        return x_hat, rate