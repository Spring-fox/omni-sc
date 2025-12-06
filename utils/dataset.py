import torch
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as transforms
import numpy as np

class DualViewDataset(Dataset):
    """Dataset that returns two augmented views for contrastive learning"""
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset
        
        # Strong augmentation for contrastive learning
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(32),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([
                transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
            ], p=0.8),
            transforms.RandomGrayscale(p=0.2),
        ])
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        img, label = self.base_dataset[idx]
        
        # Create two views
        view1 = self.transform(transforms.ToPILImage()(img))
        view2 = self.transform(transforms.ToPILImage()(img))
        
        view1 = transforms.ToTensor()(view1)
        view2 = transforms.ToTensor()(view2)
        
        return view1, view2, label


def get_cifar10_loaders(batch_size=128, num_workers=4):
    """Get CIFAR-10 dataloaders"""
    
    # Normalization
    normalize = transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2023, 0.1994, 0.2010]
    )
    
    # Train transform
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize
    ])
    
    # Test transform
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        normalize
    ])
    
    # Load datasets
    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True,
        transform=transform_train
    )
    
    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True,
        transform=transform_test
    )
    
    # For contrastive learning
    trainset_contrast = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True,
        transform=transforms.ToTensor()
    )
    trainset_contrast = DualViewDataset(trainset_contrast)
    
    # Create loaders
    train_loader = DataLoader(
        trainset, batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=True
    )
    
    contrast_loader = DataLoader(
        trainset_contrast, batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=True
    )
    
    test_loader = DataLoader(
        testset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, contrast_loader, test_loader


def add_degradation(images, degradation_type='noise', severity=0.1):
    """Add synthetic degradation to create target domain"""
    if degradation_type == 'noise':
        noise = torch.randn_like(images) * severity
        return torch.clamp(images + noise, 0, 1)
    elif degradation_type == 'blur':
        # Simple blur with avg pooling
        kernel_size = 3
        blurred = torch.nn.functional.avg_pool2d(
            images, kernel_size, stride=1, padding=kernel_size//2
        )
        return blurred
    else:
        return images