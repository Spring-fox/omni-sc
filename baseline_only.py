# baseline_only.py
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import torchvision
import torchvision.transforms as transforms

device = torch.device('cuda')
print(f"Device: {torch.cuda.get_device_name(0)}\n")

# Simple ResNet18
model = torchvision.models.resnet18(weights=None)
model.fc = nn.Linear(512, 10)
model = model.to(device)

# Data
transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

trainset = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=transform
)
trainloader = torch.utils.data.DataLoader(
    trainset, batch_size=128, shuffle=True, num_workers=4, pin_memory=True
)

testset = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=transform
)
testloader = torch.utils.data.DataLoader(
    testset, batch_size=128, shuffle=False, num_workers=4, pin_memory=True
)

# Training
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

print("Baseline ResNet18 training (10 epochs)")
print("Expected: >80% test accuracy\n")

for epoch in range(10):
    # Train
    model.train()
    train_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(trainloader, desc=f"Epoch {epoch+1}/10")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({
            'loss': f'{train_loss/(pbar.n+1):.3f}',
            'acc': f'{100.*correct/total:.1f}%'
        })
    
    train_acc = 100. * correct / total
    
    # Test
    model.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            test_total += labels.size(0)
            test_correct += predicted.eq(labels).sum().item()
    
    test_acc = 100. * test_correct / test_total
    print(f"✓ Epoch {epoch+1}: Train={train_acc:.2f}%, Test={test_acc:.2f}%\n")

print("="*60)
if test_acc > 75:
    print("✅ Baseline working! Your environment is perfect.")
    print("   Now try: python train_fixed.py")
else:
    print("⚠️  Baseline accuracy too low. Check code.")
print("="*60)