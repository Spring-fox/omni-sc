# debug_training.py
import torch
import torch.nn as nn
from models import *
from utils.dataset import get_cifar10_loaders

def diagnose_model(model, device='cuda'):
    """모델 상태 진단"""
    print("="*60)
    print("모델 진단")
    print("="*60)
    
    model.eval()
    train_loader, _, test_loader = get_cifar10_loaders(batch_size=64)
    
    # 1. 데이터 확인
    print("\n[1] 데이터 샘플 확인...")
    images, labels = next(iter(train_loader))
    print(f"  Image shape: {images.shape}")
    print(f"  Image range: [{images.min():.3f}, {images.max():.3f}]")
    print(f"  Labels: {labels[:10].tolist()}")
    
    # 2. Forward pass 확인
    print("\n[2] Forward pass 확인...")
    images = images.to(device)
    with torch.no_grad():
        outputs = model(images, training=False, quantize=False)
    
    print(f"  Logits shape: {outputs['logits'].shape}")
    print(f"  Logits range: [{outputs['logits'].min():.3f}, {outputs['logits'].max():.3f}]")
    print(f"  Predictions: {outputs['logits'].argmax(dim=1)[:10].tolist()}")
    
    # 3. Feature statistics
    print("\n[3] Feature statistics...")
    print(f"  Rate IF: {outputs.get('rate_if', 0):.6f}")
    print(f"  Rate Codec: {outputs.get('rate_codec', 0):.6f}")
    if 'features' in outputs:
        print(f"  Feature mean: {outputs['features'].mean():.6f}")
        print(f"  Feature std: {outputs['features'].std():.6f}")
    
    # 4. Gradient flow 확인
    print("\n[4] Gradient flow 확인...")
    model.train()
    images, labels = images.to(device), labels.to(device)
    
    criterion = nn.CrossEntropyLoss()
    outputs = model(images, training=True, quantize=True)
    loss = criterion(outputs['logits'], labels)
    loss.backward()
    
    # Check gradients
    has_grad = []
    no_grad = []
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            if grad_norm > 0:
                has_grad.append((name, grad_norm))
            else:
                no_grad.append(name)
    
    print(f"  Layers with gradients: {len(has_grad)}")
    print(f"  Layers without gradients: {len(no_grad)}")
    
    if has_grad:
        print("\n  Top 5 gradient norms:")
        for name, grad_norm in sorted(has_grad, key=lambda x: x[1], reverse=True)[:5]:
            print(f"    {name}: {grad_norm:.6f}")
    
    if no_grad:
        print(f"\n  ⚠️ Layers with zero gradients: {len(no_grad)}")
        for name in no_grad[:5]:
            print(f"    - {name}")
    
    # 5. 간단한 overfit 테스트
    print("\n[5] Small batch overfit test...")
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    small_batch = images[:8]
    small_labels = labels[:8]
    
    for i in range(50):
        optimizer.zero_grad()
        outputs = model(small_batch, training=True, quantize=False)
        loss = criterion(outputs['logits'], small_labels)
        loss.backward()
        optimizer.step()
        
        if i % 10 == 0:
            acc = (outputs['logits'].argmax(1) == small_labels).float().mean()
            print(f"  Step {i}: Loss={loss.item():.4f}, Acc={acc.item()*100:.1f}%")
    
    print("="*60)

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load your model
    from train import OurFramework
    model = OurFramework(skip_cyclegan=True).to(device)
    
    diagnose_model(model, device)