# models/backbone.py
import torch
import torch.nn as nn
import torchvision.models as models

class LightweightBackbone(nn.Module):
    """ResNet18-based backbone for feature extraction"""
    def __init__(self, pretrained=True):
        super().__init__()
        resnet = models.resnet18(pretrained=pretrained)
        
        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool
        )
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        
    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        return x


class BackboneTail(nn.Module):
    """Tail of backbone for task-specific processing"""
    def __init__(self, in_channels=128):
        super().__init__()
        resnet = models.resnet18(pretrained=False)
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        
    def forward(self, x):
        x = self.layer3(x)
        x = self.layer4(x)
        return x


class TaskHead(nn.Module):
    """Simple classification head"""
    def __init__(self, in_channels=512, num_classes=10):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(in_channels, num_classes)
        
    def forward(self, x):
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x