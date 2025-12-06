# utils/augmentation.py
import torchvision.transforms as transforms
import torch

class ContrastiveAugmentation:
    """
    Strong augmentation for contrastive learning
    Following MOCO-v2
    """
    def __init__(self, size=32):
        # Strong augmentation
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(size, scale=(0.2, 1.0)),
            transforms.RandomApply([
                transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
            ], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))
            ], p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.4914, 0.4822, 0.4465],
                std=[0.2023, 0.1994, 0.2010]
            )
        ])
    
    def __call__(self, x):
        """Return two augmented views"""
        return self.transform(x), self.transform(x)


def get_contrastive_cifar10_loader(batch_size=256, num_workers=4):
    """Get CIFAR-10 loader for contrastive learning"""
    from torchvision.datasets import CIFAR10
    from torch.utils.data import DataLoader
    
    # Dataset with augmentation
    transform = ContrastiveAugmentation(size=32)
    
    dataset = CIFAR10(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True  # Important for queue consistency
    )
    
    return loader