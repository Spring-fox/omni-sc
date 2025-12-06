# train_contrastive.py - STRICT PAPER VERSION WITH FREEZING STRATEGY
"""
Self-Supervised Omnipotent Feature Learning
Following Omni-ICM paper EXACTLY

Training Strategy:
  Phase 1 (Epoch 0-9): Freeze Backbone, train only IF Module
  Phase 2 (Epoch 10+): Unfreeze all, train everything
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import os
import json

from models.contrastive_framework import ContrastiveFramework
from utils.augmentation import get_contrastive_cifar10_loader


class LinearClassifier(nn.Module):
    """Simple linear classifier for evaluation"""
    def __init__(self, in_features=128, num_classes=10):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)
    
    def forward(self, x):
        return self.fc(x)


def freeze_backbone(model):
    """Freeze backbone and norm layers (query encoder only)"""
    print("  🔒 Freezing Backbone...")
    for param in model.backbone_q.parameters():
        param.requires_grad = False
    for param in model.norm_q.parameters():
        param.requires_grad = False


def unfreeze_backbone(model):
    """Unfreeze backbone and norm layers"""
    print("  🔓 Unfreezing Backbone...")
    for param in model.backbone_q.parameters():
        param.requires_grad = True
    for param in model.norm_q.parameters():
        param.requires_grad = True


def get_test_loader(batch_size=256):
    """Get CIFAR-10 test loader"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        )
    ])
    
    test_dataset = datasets.CIFAR10(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    return test_loader


def get_train_loader_for_eval(batch_size=256):
    """Get CIFAR-10 train loader for evaluation (no augmentation)"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        )
    ])
    
    train_dataset = datasets.CIFAR10(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader


@torch.no_grad()
def extract_features(model, data_loader, device):
    """Extract features from the model"""
    model.eval()
    
    all_features = []
    all_labels = []
    
    for images, labels in tqdm(data_loader, desc="Extracting features", leave=False):
        images = images.to(device)
        
        # Forward through backbone + IF module
        h = model.backbone_q(images)
        h = model.norm_q(h)
        f, _, _ = model.if_module_q(h, training=False)
        
        # Global average pooling
        features = torch.nn.functional.adaptive_avg_pool2d(f, 1).flatten(1)
        
        all_features.append(features.cpu())
        all_labels.append(labels)
    
    all_features = torch.cat(all_features)
    all_labels = torch.cat(all_labels)
    
    return all_features, all_labels


def linear_probing_evaluation(model, train_loader, test_loader, device, epochs=100):
    """Linear probing evaluation"""
    print("  [Linear Probing] Extracting features...")
    
    # Extract features
    train_features, train_labels = extract_features(model, train_loader, device)
    test_features, test_labels = extract_features(model, test_loader, device)
    
    # Create linear classifier
    classifier = LinearClassifier(
        in_features=train_features.shape[1],
        num_classes=10
    ).to(device)
    
    # Optimizer
    optimizer = optim.SGD(classifier.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    criterion = nn.CrossEntropyLoss()
    
    # Create data loaders from features
    train_dataset = torch.utils.data.TensorDataset(train_features, train_labels)
    train_feat_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    
    test_dataset = torch.utils.data.TensorDataset(test_features, test_labels)
    test_feat_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
    
    print(f"  [Linear Probing] Training classifier for {epochs} epochs...")
    
    # Train linear classifier
    best_acc = 0.0
    for epoch in range(epochs):
        classifier.train()
        for features, labels in train_feat_loader:
            features, labels = features.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = classifier(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        scheduler.step()
        
        # Evaluate
        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            classifier.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for features, labels in test_feat_loader:
                    features, labels = features.to(device), labels.to(device)
                    outputs = classifier(features)
                    _, predicted = outputs.max(1)
                    total += labels.size(0)
                    correct += predicted.eq(labels).sum().item()
            
            acc = 100. * correct / total
            best_acc = max(best_acc, acc)
            
            if epoch == epochs - 1:
                print(f"  [Linear Probing] Final Acc: {acc:.2f}%")
    
    return best_acc


@torch.no_grad()
def knn_evaluation(model, train_loader, test_loader, device, k=200):
    """KNN evaluation"""
    print("  [KNN] Extracting features...")
    
    # Extract features
    train_features, train_labels = extract_features(model, train_loader, device)
    test_features, test_labels = extract_features(model, test_loader, device)
    
    # Move to device
    train_features = train_features.to(device)
    train_labels = train_labels.to(device)
    test_features = test_features.to(device)
    test_labels = test_labels.to(device)
    
    # Normalize features
    train_features = torch.nn.functional.normalize(train_features, dim=1)
    test_features = torch.nn.functional.normalize(test_features, dim=1)
    
    print(f"  [KNN] Computing k={k} nearest neighbors...")
    
    # Compute similarities
    num_test = test_features.size(0)
    correct = 0
    batch_size = 100
    
    for i in range(0, num_test, batch_size):
        end = min(i + batch_size, num_test)
        batch_features = test_features[i:end]
        batch_labels = test_labels[i:end]
        
        # Compute similarity with all training samples
        similarities = torch.mm(batch_features, train_features.t())
        
        # Get top-k
        _, indices = similarities.topk(k, dim=1, largest=True, sorted=True)
        
        # Get labels of top-k
        top_k_labels = train_labels[indices]
        
        # Vote
        predictions = torch.mode(top_k_labels, dim=1)[0]
        
        correct += predictions.eq(batch_labels).sum().item()
    
    acc = 100. * correct / num_test
    print(f"  [KNN] Accuracy: {acc:.2f}%")
    
    return acc


def train_phase1_if_only(model, train_loader, optimizer, scheduler, criterion, 
                          device, start_epoch, end_epoch, history):
    """
    Phase 1: Train only IF Module (Backbone frozen)
    Epochs 0-9 in paper
    """
    print("\n" + "="*70)
    print("PHASE 1: IF MODULE ONLY (Backbone Frozen)")
    print(f"  Epochs {start_epoch+1} - {end_epoch}")
    print("="*70)
    
    freeze_backbone(model)
    
    # Count trainable parameters
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {trainable:,}\n")
    
    for epoch in range(start_epoch, end_epoch):
        model.train()
        
        total_losses = []
        contrastive_losses = []
        entropy_losses = []
        rates = []
        
        pbar = tqdm(train_loader, desc=f"Phase1 Epoch {epoch+1}/{end_epoch}")
        
        for (im_q, im_k), _ in pbar:
            im_q = im_q.to(device)
            im_k = im_k.to(device)
            
            optimizer.zero_grad()
            
            # Forward
            outputs = model(im_q, im_k, training=True)
            
            # Losses
            contrastive_loss = criterion(outputs['logits'], outputs['labels'])
            entropy_loss = outputs['entropy_loss']
            total_loss = contrastive_loss + 0.1 * entropy_loss
            
            # Backward
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                filter(lambda p: p.requires_grad, model.parameters()),
                max_norm=1.0
            )
            optimizer.step()
            
            # Metrics
            total_losses.append(total_loss.item())
            contrastive_losses.append(contrastive_loss.item())
            entropy_losses.append(entropy_loss.item())
            rates.append(outputs['rate'].item())
            
            pbar.set_postfix({
                'loss': f'{sum(total_losses)/len(total_losses):.3f}',
                'contrast': f'{sum(contrastive_losses)/len(contrastive_losses):.3f}'
            })
        
        scheduler.step()
        
        # Save metrics
        history['train_loss'].append(sum(total_losses) / len(total_losses))
        history['contrastive_loss'].append(sum(contrastive_losses) / len(contrastive_losses))
        history['entropy_loss'].append(sum(entropy_losses) / len(entropy_losses))
        history['rate'].append(sum(rates) / len(rates))
        history['epoch'].append(epoch + 1)
        history['phase'].append(1)
        
        print(f"\nEpoch {epoch+1}: Loss={history['train_loss'][-1]:.4f}, "
              f"Contrastive={history['contrastive_loss'][-1]:.4f}")


def train_phase2_all_modules(model, train_loader, train_eval_loader, test_loader,
                              optimizer, scheduler, criterion, device, 
                              start_epoch, end_epoch, history, eval_freq=1):
    """
    Phase 2: Train all modules (Backbone unfrozen)
    Epochs 10+ in paper
    """
    print("\n" + "="*70)
    print("PHASE 2: ALL MODULES (Backbone Unfrozen)")
    print(f"  Epochs {start_epoch+1} - {end_epoch}")
    print("="*70)
    
    unfreeze_backbone(model)
    
    # Count trainable parameters
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {trainable:,}\n")
    
    for epoch in range(start_epoch, end_epoch):
        # ========== TRAINING ==========
        model.train()
        
        total_losses = []
        contrastive_losses = []
        entropy_losses = []
        rates = []
        
        pbar = tqdm(train_loader, desc=f"Phase2 Epoch {epoch+1}/{end_epoch}")
        
        for (im_q, im_k), _ in pbar:
            im_q = im_q.to(device)
            im_k = im_k.to(device)
            
            optimizer.zero_grad()
            
            # Forward
            outputs = model(im_q, im_k, training=True)
            
            # Losses
            contrastive_loss = criterion(outputs['logits'], outputs['labels'])
            entropy_loss = outputs['entropy_loss']
            total_loss = contrastive_loss + 0.1 * entropy_loss
            
            # Backward
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                filter(lambda p: p.requires_grad, model.parameters()),
                max_norm=1.0
            )
            optimizer.step()
            
            # Metrics
            total_losses.append(total_loss.item())
            contrastive_losses.append(contrastive_loss.item())
            entropy_losses.append(entropy_loss.item())
            rates.append(outputs['rate'].item())
            
            pbar.set_postfix({
                'loss': f'{sum(total_losses)/len(total_losses):.3f}',
                'contrast': f'{sum(contrastive_losses)/len(contrastive_losses):.3f}'
            })
        
        scheduler.step()
        
        # Epoch summary
        avg_total = sum(total_losses) / len(total_losses)
        avg_contrast = sum(contrastive_losses) / len(contrastive_losses)
        avg_entropy = sum(entropy_losses) / len(entropy_losses)
        avg_rate = sum(rates) / len(rates)
        
        print(f"\nEpoch {epoch+1}: Loss={avg_total:.4f}, Contrastive={avg_contrast:.4f}")
        
        # ========== EVALUATION ==========
        knn_acc = 0.0
        test_acc = 0.0
        
        if (epoch + 1) % eval_freq == 0:
            print(f"{'='*70}")
            print(f"Evaluation")
            print(f"{'='*70}")
            
            # KNN (every eval_freq epochs)
            knn_acc = knn_evaluation(model, train_eval_loader, test_loader, device, k=200)
            
            # Linear probing (every 5 epochs or last epoch)
            if (epoch + 1) % 5 == 0 or epoch == end_epoch - 1:
                test_acc = linear_probing_evaluation(
                    model, train_eval_loader, test_loader, device, epochs=100
                )
        
        # Save metrics
        history['train_loss'].append(avg_total)
        history['contrastive_loss'].append(avg_contrast)
        history['entropy_loss'].append(avg_entropy)
        history['rate'].append(avg_rate)
        history['test_acc'].append(test_acc)
        history['knn_acc'].append(knn_acc)
        history['epoch'].append(epoch + 1)
        history['phase'].append(2)
        
        # Save checkpoint
        if (epoch + 1) % 10 == 0 or epoch == end_epoch - 1:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'history': history,
            }, f'checkpoints/contrastive_epoch{epoch+1}.pth')
            print(f"✓ Checkpoint saved\n")


def train_contrastive(total_epochs=50, batch_size=256, eval_freq=1, device='cuda'):
    """
    Complete training with two-phase strategy
    
    Phase 1 (0-9): Backbone frozen, train IF Module only
    Phase 2 (10+): All modules training
    """
    print("="*70)
    print("OMNIPOTENT FEATURE LEARNING")
    print("  Paper: 'Image Coding for Machines with Omnipotent Feature Learning'")
    print("  Strategy: Two-phase training with backbone freezing")
    print("="*70 + "\n")
    
    # Model
    model = ContrastiveFramework(
        dim=128,
        K=65536,
        m=0.999,
        T=0.2
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}\n")
    
    # Optimizer
    optimizer = optim.SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.03,
        momentum=0.9,
        weight_decay=1e-4
    )
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, total_epochs)
    
    # Loss
    criterion = nn.CrossEntropyLoss()
    
    # Data
    print("Loading data...")
    train_loader = get_contrastive_cifar10_loader(batch_size=batch_size)
    train_eval_loader = get_train_loader_for_eval(batch_size=256)
    test_loader = get_test_loader(batch_size=256)
    print(f"Training batches per epoch: {len(train_loader)}\n")
    
    # History
    history = {
        'train_loss': [],
        'contrastive_loss': [],
        'entropy_loss': [],
        'rate': [],
        'test_acc': [],
        'knn_acc': [],
        'epoch': [],
        'phase': []
    }
    
    # ========== PHASE 1: IF Module Only (0-9) ==========
    phase1_epochs = 10
    train_phase1_if_only(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        device=device,
        start_epoch=0,
        end_epoch=phase1_epochs,
        history=history
    )
    
    # ========== PHASE 2: All Modules (10+) ==========
    train_phase2_all_modules(
        model=model,
        train_loader=train_loader,
        train_eval_loader=train_eval_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        device=device,
        start_epoch=phase1_epochs,
        end_epoch=total_epochs,
        history=history,
        eval_freq=eval_freq
    )
    
    # ========== FINAL SAVE ==========
    torch.save(model.state_dict(), 'checkpoints/omnipotent_features_final.pth')
    
    with open('results/contrastive_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    print("\n" + "="*70)
    print("TRAINING COMPLETED!")
    print("="*70)
    print(f"Final Loss: {history['train_loss'][-1]:.4f}")
    if len([x for x in history['knn_acc'] if x > 0]) > 0:
        best_knn = max([x for x in history['knn_acc'] if x > 0])
        print(f"Best KNN Acc: {best_knn:.2f}%")
    if len([x for x in history['test_acc'] if x > 0]) > 0:
        best_linear = max([x for x in history['test_acc'] if x > 0])
        print(f"Best Linear Probing Acc: {best_linear:.2f}%")
    print(f"\nModel saved to: checkpoints/omnipotent_features_final.pth")
    print("="*70)
    
    return model, history


if __name__ == "__main__":
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}\n")
    
    # Run training
    train_contrastive(
        total_epochs=50,  # 200 in paper
        batch_size=256,
        eval_freq=1,
        device=device
    )