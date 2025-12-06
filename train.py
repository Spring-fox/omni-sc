# train.py - STRICT PAPER VERSION (NO RESIDUAL)
"""
Omni-ICM Paper Implementation
- NO residual connection in IF Module
- Two-phase training: IF only → All modules
- SGD optimizer with momentum
- Loss: Task + 0.1·Entropy (as in paper)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
import json

from models import LightweightBackbone, BackboneTail, TaskHead, IFModule, FeatureCodec
from utils import get_cifar10_loaders, AverageMeter, calculate_accuracy


class OurFramework(nn.Module):
    """
    Complete framework for Image Coding for Machines
    
    Architecture:
        Image → Backbone Head → IF Module → Codec → Backbone Tail → Task Head
    
    Key: NO residual connection (strict paper version)
    """
    def __init__(self):
        super().__init__()
        
        # Stage 1: Feature Extraction
        self.backbone = LightweightBackbone(pretrained=True)
        self.feature_norm = nn.BatchNorm2d(128)
        
        # Stage 2: Information Filtering (NO residual inside!)
        self.if_module = IFModule(in_channels=128, latent_channels=64)
        
        # Stage 3: Feature Compression
        self.codec = FeatureCodec(in_channels=128, bottleneck_channels=96)
        
        # Stage 4: Task Prediction
        self.backbone_tail = BackboneTail(in_channels=128)
        self.task_head = TaskHead(in_channels=512, num_classes=10)
    
    def forward(self, x, training=True, epoch=0, use_if=True, use_codec=False):
        """
        Forward pass with progressive module activation
        
        Args:
            x: Input images [B, 3, 32, 32]
            training: Training mode flag
            epoch: Current epoch (for progressive training)
            use_if: Whether to use IF module
            use_codec: Whether to use codec
        
        Returns:
            dict with logits, losses, and rates
        """
        # 1. Feature Extraction (always on)
        h = self.backbone(x)
        h = self.feature_norm(h)  # [B, 128, 8, 8]
        
        # 2. Information Filtering (optional)
        if use_if:
            f, entropy_loss, rate_if = self.if_module(h, training=training)
        else:
            f = h
            entropy_loss = torch.tensor(0.0, device=x.device)
            rate_if = torch.tensor(0.0, device=x.device)
        
        # 3. Codec (optional, typically for later epochs)
        if use_codec:
            # Progressive quantization
            quantize = (epoch >= 25) and training
            f_hat, rate_codec = self.codec(f, quantize=quantize)
        else:
            f_hat = f
            rate_codec = torch.tensor(0.0, device=x.device)
        
        # 4. Task Prediction
        features = self.backbone_tail(f_hat)  # [B, 512, 1, 1]
        logits = self.task_head(features)     # [B, 10]
        
        return {
            'logits': logits,
            'entropy_loss': entropy_loss,
            'rate_if': rate_if,
            'rate_codec': rate_codec,
            'features': f_hat
        }


def train_phase1_if_only(model, train_loader, test_loader, device='cuda', epochs=10):
    """
    Phase 1: Train ONLY IF Module (Epoch 0-9)
    
    Following paper:
    - Freeze backbone and task head
    - Train only IF module
    - Loss: Task + 0.1·Entropy
    - Optimizer: SGD with momentum
    """
    print("\n" + "="*70)
    print("PHASE 1: IF Module Training (Epochs 0-9)")
    print("  - Backbone: FROZEN")
    print("  - IF Module: TRAINING")
    print("  - Task Head: FROZEN")
    print("  - Loss: Task + 0.1·Entropy")
    print("="*70 + "\n")
    
    # Freeze everything except IF Module
    for param in model.parameters():
        param.requires_grad = False
    for param in model.if_module.parameters():
        param.requires_grad = True
    
    # Optimizer: SGD as in paper
    optimizer = optim.SGD(
        model.if_module.parameters(),
        lr=0.03,
        momentum=0.9,
        weight_decay=1e-4
    )
    
    criterion = nn.CrossEntropyLoss()
    history = {'train_loss': [], 'train_acc': [], 'test_acc': [], 'epoch': []}
    
    for epoch in range(epochs):
        # ========== Training ==========
        model.train()
        losses = AverageMeter()
        task_losses = AverageMeter()
        entropy_losses = AverageMeter()
        accs = AverageMeter()
        
        pbar = tqdm(train_loader, desc=f"Phase1 Epoch {epoch+1}/{epochs}")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            # Forward (use IF module, no codec)
            outputs = model(
                images, 
                training=True, 
                epoch=epoch,
                use_if=True,
                use_codec=False
            )
            
            # Loss: Task + α·Entropy (α=0.1 as in paper)
            task_loss = criterion(outputs['logits'], labels)
            entropy_loss = outputs['entropy_loss']
            
            total_loss = task_loss + 0.1 * entropy_loss
            
            # Backward
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.if_module.parameters(), 
                max_norm=1.0
            )
            optimizer.step()
            
            # Metrics
            acc = calculate_accuracy(outputs['logits'], labels)
            losses.update(total_loss.item(), images.size(0))
            task_losses.update(task_loss.item(), images.size(0))
            entropy_losses.update(entropy_loss.item(), images.size(0))
            accs.update(acc, images.size(0))
            
            pbar.set_postfix({
                'loss': f'{losses.avg:.3f}',
                'task': f'{task_losses.avg:.3f}',
                'ent': f'{entropy_losses.avg:.3f}',
                'acc': f'{accs.avg:.1f}%'
            })
        
        # ========== Testing ==========
        model.eval()
        test_accs = AverageMeter()
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(
                    images, 
                    training=False, 
                    epoch=epoch,
                    use_if=True,
                    use_codec=False
                )
                acc = calculate_accuracy(outputs['logits'], labels)
                test_accs.update(acc, images.size(0))
        
        print(f"\nPhase1 Epoch {epoch+1}:")
        print(f"  Train: Loss={losses.avg:.4f}, Task={task_losses.avg:.4f}, "
              f"Entropy={entropy_losses.avg:.4f}, Acc={accs.avg:.2f}%")
        print(f"  Test:  Acc={test_accs.avg:.2f}%")
        
        # Save history
        history['train_loss'].append(losses.avg)
        history['train_acc'].append(accs.avg)
        history['test_acc'].append(test_accs.avg)
        history['epoch'].append(epoch + 1)
    
    return history


def train_phase2_all_modules(model, train_loader, test_loader, device='cuda', 
                             start_epoch=10, total_epochs=50):
    """
    Phase 2: Train All Modules (Epoch 10+)
    
    Following paper:
    - Unfreeze all modules
    - Progressive codec introduction
    - Loss: Task + 0.1·Entropy + λ·Rate
    - Optimizer: SGD with different LRs
    """
    print("\n" + "="*70)
    print(f"PHASE 2: Full Training (Epochs {start_epoch}-{total_epochs})")
    print("  - All modules: TRAINING")
    print("  - Codec: From epoch 20")
    print("  - Loss: Task + 0.1·Entropy + λ·Rate")
    print("="*70 + "\n")
    
    # Unfreeze all
    for param in model.parameters():
        param.requires_grad = True
    
    # Optimizer: Different learning rates
    optimizer = optim.SGD([
        {'params': model.backbone.parameters(), 'lr': 0.01},
        {'params': model.feature_norm.parameters(), 'lr': 0.03},
        {'params': model.if_module.parameters(), 'lr': 0.03},
        {'params': model.codec.parameters(), 'lr': 0.03},
        {'params': model.backbone_tail.parameters(), 'lr': 0.01},
        {'params': model.task_head.parameters(), 'lr': 0.03}
    ], momentum=0.9, weight_decay=1e-4)
    
    # Scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=total_epochs - start_epoch
    )
    
    criterion = nn.CrossEntropyLoss()
    history = {'train_loss': [], 'train_acc': [], 'test_acc': [], 
               'rate': [], 'epoch': []}
    best_acc = 0
    
    for epoch in range(start_epoch, total_epochs):
        # ========== Training ==========
        model.train()
        losses = AverageMeter()
        task_losses = AverageMeter()
        entropy_losses = AverageMeter()
        accs = AverageMeter()
        rates = AverageMeter()
        
        # Progressive codec introduction
        use_codec = (epoch >= 20)
        
        # Loss weight scheduling
        if epoch < 20:
            lambda_rate = 0.0
        elif epoch < 30:
            # Warmup
            progress = (epoch - 20) / 10
            lambda_rate = 0.01 * progress
        else:
            lambda_rate = 0.01
        
        pbar = tqdm(train_loader, desc=f"Phase2 Epoch {epoch+1}/{total_epochs}")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            # Forward
            outputs = model(
                images, 
                training=True, 
                epoch=epoch,
                use_if=True,
                use_codec=use_codec
            )
            
            # Loss
            task_loss = criterion(outputs['logits'], labels)
            entropy_loss = outputs['entropy_loss']
            rate_loss = outputs['rate_if'] + outputs['rate_codec']
            
            total_loss = task_loss + 0.1 * entropy_loss + lambda_rate * rate_loss
            
            # Backward
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            
            # Metrics
            acc = calculate_accuracy(outputs['logits'], labels)
            losses.update(total_loss.item(), images.size(0))
            task_losses.update(task_loss.item(), images.size(0))
            entropy_losses.update(entropy_loss.item(), images.size(0))
            accs.update(acc, images.size(0))
            rates.update(rate_loss.item(), images.size(0))
            
            pbar.set_postfix({
                'loss': f'{losses.avg:.3f}',
                'task': f'{task_losses.avg:.3f}',
                'acc': f'{accs.avg:.1f}%',
                'rate': f'{rates.avg:.4f}'
            })
        
        scheduler.step()
        
        # ========== Testing ==========
        model.eval()
        test_accs = AverageMeter()
        test_rates = AverageMeter()
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(
                    images, 
                    training=False, 
                    epoch=epoch,
                    use_if=True,
                    use_codec=use_codec
                )
                acc = calculate_accuracy(outputs['logits'], labels)
                rate = (outputs['rate_if'] + outputs['rate_codec']).item()
                test_accs.update(acc, images.size(0))
                test_rates.update(rate, images.size(0))
        
        # Stage name
        if epoch < 20:
            stage = "IF Only"
        elif epoch < 30:
            stage = "Codec Warmup"
        else:
            stage = "Full System"
        
        print(f"\nPhase2 Epoch {epoch+1} [{stage}]:")
        print(f"  Train: Loss={losses.avg:.4f}, Task={task_losses.avg:.4f}, "
              f"Entropy={entropy_losses.avg:.4f}, Acc={accs.avg:.2f}%")
        print(f"  Test:  Acc={test_accs.avg:.2f}%, Rate={test_rates.avg:.6f}")
        
        # Save history
        history['train_loss'].append(losses.avg)
        history['train_acc'].append(accs.avg)
        history['test_acc'].append(test_accs.avg)
        history['rate'].append(rates.avg)
        history['epoch'].append(epoch + 1)
        
        # Save best model
        if test_accs.avg > best_acc:
            best_acc = test_accs.avg
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
            }, 'checkpoints/best_model_strict_paper.pth')
            print(f"  ✓ Saved best model (acc={best_acc:.2f}%)")
        
        # Periodic checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'history': history,
            }, f'checkpoints/checkpoint_epoch{epoch+1}.pth')
    
    return history, best_acc


def train_complete(epochs=50, batch_size=128, device='cuda'):
    """
    Complete training pipeline
    
    Phase 1 (0-9):   IF Module only
    Phase 2 (10+):   All modules
    """
    print("\n" + "="*70)
    print("COMPLETE TRAINING PIPELINE")
    print("  Following Omni-ICM paper strictly")
    print("  NO RESIDUAL CONNECTION")
    print("="*70)
    
    # Setup
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Model
    model = OurFramework().to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Data
    train_loader, _, test_loader = get_cifar10_loaders(batch_size=batch_size)
    print(f"Train batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # ========== Phase 1: IF Module Only ==========
    history_phase1 = train_phase1_if_only(
        model, train_loader, test_loader, 
        device=device, epochs=10
    )
    
    # ========== Phase 2: All Modules ==========
    history_phase2, best_acc = train_phase2_all_modules(
        model, train_loader, test_loader,
        device=device, start_epoch=10, total_epochs=epochs
    )
    
    # ========== Combine History ==========
    complete_history = {
        'train_loss': history_phase1['train_loss'] + history_phase2['train_loss'],
        'train_acc': history_phase1['train_acc'] + history_phase2['train_acc'],
        'test_acc': history_phase1['test_acc'] + history_phase2['test_acc'],
        'rate': [0.0] * 10 + history_phase2['rate'],  # No rate in phase 1
        'epoch': list(range(1, epochs + 1))
    }
    
    # Save complete history
    with open('results/training_history_strict_paper.json', 'w') as f:
        json.dump(complete_history, f, indent=2)
    
    # ========== Final Summary ==========
    print("\n" + "="*70)
    print("TRAINING COMPLETED!")
    print("="*70)
    print(f"Best test accuracy: {best_acc:.2f}%")
    print(f"Final train accuracy: {complete_history['train_acc'][-1]:.2f}%")
    print(f"Final test accuracy: {complete_history['test_acc'][-1]:.2f}%")
    print(f"Final rate: {complete_history['rate'][-1]:.6f}")
    print("="*70)
    print("\nCheckpoints saved to: checkpoints/")
    print("History saved to: results/training_history_strict_paper.json")
    print("\n✓ All done!\n")
    
    return model, complete_history


if __name__ == "__main__":
    # Run complete training
    model, history = train_complete(
        epochs=50,       # 200 in paper, but 50 for faster testing
        batch_size=128,
        device='cuda'
    )