# train.py - COMPLETELY FIXED
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
import json

from models import LightweightBackbone, BackboneTail, TaskHead, IFModule, FeatureCodec
from utils import get_cifar10_loaders, AverageMeter, calculate_accuracy


class OurFramework(nn.Module):
    """Fixed framework - residual now inside IF module"""
    def __init__(self):
        super().__init__()
        
        self.backbone = LightweightBackbone(pretrained=True)
        self.if_module = IFModule(in_channels=128, latent_channels=64)
        self.codec = FeatureCodec(in_channels=128, bottleneck_channels=32)
        self.backbone_tail = BackboneTail(in_channels=128)
        self.task_head = TaskHead(in_channels=512, num_classes=10)
        
        # Feature normalization
        self.feature_norm = nn.BatchNorm2d(128)
    
    def forward(self, x, training=True, epoch=0):
        """
        Progressive training strategy:
        - Epoch 0-4:   Baseline only (no IF/codec)
        - Epoch 5-14:  + IF Module (no codec)
        - Epoch 15+:   + Codec (full pipeline)
        """
        # Stage 1: Feature extraction
        h = self.backbone(x)
        h = self.feature_norm(h)
        
        # Progressive introduction
        use_if = epoch >= 5
        use_codec = epoch >= 15
        
        if use_if:
            # Use IF module (with built-in residual!)
            f, entropy_loss, rate_if = self.if_module(h, training=training)
            
            if use_codec:
                # Apply codec
                f_hat, rate_codec = self.codec(f, quantize=training)
            else:
                f_hat = f
                rate_codec = torch.tensor(0.0, device=x.device)
        else:
            # Baseline: no IF module
            f_hat = h
            entropy_loss = torch.tensor(0.0, device=x.device)
            rate_if = torch.tensor(0.0, device=x.device)
            rate_codec = torch.tensor(0.0, device=x.device)
        
        # Backbone tail + task head
        features = self.backbone_tail(f_hat)
        logits = self.task_head(features)
        
        return {
            'logits': logits,
            'entropy_loss': entropy_loss,
            'rate_if': rate_if,
            'rate_codec': rate_codec,
            'features': f_hat,
            'residual_weight': self.if_module.residual_weight if use_if else None
        }


def train_progressive(epochs=50, batch_size=128, lr=1e-3, device='cuda'):
    """Progressive training with PROPER loss weights"""
    
    print("="*70)
    print("FIXED Progressive Training Strategy:")
    print("  Epoch 0-4:   Baseline (warmup)")
    print("  Epoch 5-14:  + IF Module (with proper weights)")
    print("  Epoch 15+:   + Codec (full system)")
    print("="*70)
    
    # Model
    model = OurFramework().to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")
    
    # Optimizer with differential learning rates
    backbone_params = list(model.backbone.parameters()) + \
                     list(model.backbone_tail.parameters())
    if_params = list(model.if_module.parameters())
    codec_params = list(model.codec.parameters())
    other_params = list(model.task_head.parameters()) + \
                  list(model.feature_norm.parameters())
    
    optimizer = optim.Adam([
        {'params': backbone_params, 'lr': lr * 0.1},      # Small LR
        {'params': if_params, 'lr': lr * 0.5},           # Medium LR
        {'params': codec_params, 'lr': lr * 0.5},        # Medium LR
        {'params': other_params, 'lr': lr}               # Full LR
    ], weight_decay=1e-4)
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    
    criterion = nn.CrossEntropyLoss()
    
    # Data
    train_loader, _, test_loader = get_cifar10_loaders(batch_size=batch_size)
    
    # History
    history = {
        'train_loss': [], 'train_acc': [], 'test_acc': [],
        'task_loss': [], 'entropy_loss': [], 'rate': [], 
        'residual_weight': [], 'epoch': []
    }
    
    best_acc = 0
    
    for epoch in range(epochs):
        # ============ Training ============
        model.train()
        losses = AverageMeter()
        task_losses = AverageMeter()
        entropy_losses = AverageMeter()
        accs = AverageMeter()
        rates = AverageMeter()
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(images, training=True, epoch=epoch)
            
            task_loss = criterion(outputs['logits'], labels)
            
            # ========== CRITICAL: FIXED Loss Weighting ==========
            if epoch >= 5:  # Start IF module from epoch 5
                if epoch < 10:
                    # Warmup phase (epoch 5-9)
                    progress = (epoch - 5) / 5  # 0 -> 1
                    lambda_entropy = 0.001 + 0.009 * progress  # 0.001 -> 0.01
                    lambda_rate = 0.0001 + 0.0009 * progress   # 0.0001 -> 0.001
                elif epoch < 15:
                    # Growing phase (epoch 10-14)
                    lambda_entropy = 0.01
                    lambda_rate = 0.001
                else:
                    # Full training (epoch 15+)
                    lambda_entropy = 0.05  # Even stronger!
                    lambda_rate = 0.005
                
                entropy_loss = outputs['entropy_loss']
                rate_loss = outputs['rate_if'] + outputs['rate_codec']
                
                total_loss = task_loss + \
                            lambda_entropy * entropy_loss + \
                            lambda_rate * rate_loss
                
                entropy_losses.update(entropy_loss.item(), images.size(0))
            else:
                total_loss = task_loss
                rate_loss = torch.tensor(0.0)
            
            total_loss.backward()
            
            # Gradient clipping (gentler)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            
            optimizer.step()
            
            # Metrics
            acc = calculate_accuracy(outputs['logits'], labels)
            losses.update(total_loss.item(), images.size(0))
            task_losses.update(task_loss.item(), images.size(0))
            accs.update(acc, images.size(0))
            
            rate_val = rate_loss.item() if isinstance(rate_loss, torch.Tensor) else 0
            rates.update(rate_val, images.size(0))
            
            pbar.set_postfix({
                'loss': f'{losses.avg:.3f}',
                'task': f'{task_losses.avg:.3f}',
                'acc': f'{accs.avg:.1f}%',
                'rate': f'{rates.avg:.4f}'
            })
        
        scheduler.step()
        
        # ============ Testing ============
        model.eval()
        test_accs = AverageMeter()
        test_rates = AverageMeter()
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images, training=False, epoch=epoch)
                
                acc = calculate_accuracy(outputs['logits'], labels)
                rate = (outputs['rate_if'] + outputs['rate_codec']).item()
                
                test_accs.update(acc, images.size(0))
                test_rates.update(rate, images.size(0))
        
        # Stage name
        if epoch < 5:
            stage = "Baseline"
        elif epoch < 15:
            stage = "IF Module"
        else:
            stage = "Full System"
        
        # Get residual weight
        if outputs['residual_weight'] is not None:
            alpha = torch.sigmoid(outputs['residual_weight']).item()
        else:
            alpha = 0.0
        
        print(f"\nEpoch {epoch+1} [{stage}]:")
        print(f"  Train: Loss={losses.avg:.4f}, Task={task_losses.avg:.4f}, "
              f"Entropy={entropy_losses.avg:.4f}, Acc={accs.avg:.2f}%")
        print(f"  Test:  Acc={test_accs.avg:.2f}%, Rate={test_rates.avg:.6f}")
        if alpha > 0:
            print(f"  Residual α={alpha:.3f} (0=full residual, 1=full filtered)")
        
        # WARNING: Check for collapse
        if epoch >= 5 and test_accs.avg < 20:
            print("\n⚠️  WARNING: Test accuracy collapsed!")
            print("    This shouldn't happen with the fixed version.")
            print("    Continuing training...")
        
        # Save history
        history['train_loss'].append(losses.avg)
        history['task_loss'].append(task_losses.avg)
        history['entropy_loss'].append(entropy_losses.avg)
        history['train_acc'].append(accs.avg)
        history['test_acc'].append(test_accs.avg)
        history['rate'].append(rates.avg)
        history['residual_weight'].append(alpha)
        history['epoch'].append(epoch + 1)
        
        # Save best
        if test_accs.avg > best_acc:
            best_acc = test_accs.avg
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
            }, 'checkpoints/best_model_fixed.pth')
            print(f"  ✓ Saved best model (acc={best_acc:.2f}%)")
        
        # Periodic checkpoints
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'history': history,
            }, f'checkpoints/checkpoint_epoch{epoch+1}_fixed.pth')
    
    return model, history


if __name__ == "__main__":
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}\n")
    
    print("🚀 Starting FIXED training...")
    print("Key improvements:")
    print("  1. Residual connection inside IF module")
    print("  2. ResBlocks + BatchNorm")
    print("  3. Proper loss weights (100x stronger)")
    print("  4. Learnable residual weight\n")
    
    model, history = train_progressive(
        epochs=50,
        batch_size=128,
        lr=1e-3,
        device=device
    )
    
    with open('results/training_history_fixed.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    print("\n" + "="*70)
    print("Training Completed!")
    print(f"Best test accuracy: {max(history['test_acc']):.2f}%")
    print(f"Final train accuracy: {history['train_acc'][-1]:.2f}%")
    print(f"Final residual α: {history['residual_weight'][-1]:.3f}")
    print("="*70)