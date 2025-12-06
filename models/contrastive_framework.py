# models/contrastive_framework.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbone import LightweightBackbone
from .if_module import IFModule


class ContrastiveFramework(nn.Module):
    """
    MOCO-v2 style contrastive learning framework with IF Module
    
    Key components:
    1. Query encoder (trainable)
    2. Key encoder (momentum updated)
    3. Queue for negative samples
    4. IF Module for information filtering
    """
    def __init__(self, dim=128, K=65536, m=0.999, T=0.2):
        """
        Args:
            dim: Feature dimension for contrastive learning
            K: Queue size (number of negative samples)
            m: Momentum coefficient for updating key encoder
            T: Temperature parameter for softmax
        """
        super().__init__()
        
        self.K = K
        self.m = m
        self.T = T
        
        # ========== Query Encoder ==========
        self.backbone_q = LightweightBackbone(pretrained=True)
        self.norm_q = nn.BatchNorm2d(128)
        self.if_module_q = IFModule(in_channels=128, latent_channels=64)
        
        # Projection head
        self.projection_q = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, dim)
        )
        
        # ========== Key Encoder (Momentum) ==========
        self.backbone_k = LightweightBackbone(pretrained=True)
        self.norm_k = nn.BatchNorm2d(128)
        self.if_module_k = IFModule(in_channels=128, latent_channels=64)
        
        self.projection_k = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, dim)
        )
        
        # Copy query to key
        self._init_key_encoder()
        
        # Freeze key encoder
        for param in self.backbone_k.parameters():
            param.requires_grad = False
        for param in self.norm_k.parameters():
            param.requires_grad = False
        for param in self.if_module_k.parameters():
            param.requires_grad = False
        for param in self.projection_k.parameters():
            param.requires_grad = False
        
        # ========== Queue ==========
        self.register_buffer("queue", torch.randn(dim, K))
        self.queue = F.normalize(self.queue, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
    
    def _init_key_encoder(self):
        """Initialize key encoder with query encoder"""
        # Backbone
        for param_q, param_k in zip(self.backbone_q.parameters(), 
                                     self.backbone_k.parameters()):
            param_k.data.copy_(param_q.data)
        
        # Norm
        for param_q, param_k in zip(self.norm_q.parameters(), 
                                     self.norm_k.parameters()):
            param_k.data.copy_(param_q.data)
        
        # IF Module
        for param_q, param_k in zip(self.if_module_q.parameters(), 
                                     self.if_module_k.parameters()):
            param_k.data.copy_(param_q.data)
        
        # Projection
        for param_q, param_k in zip(self.projection_q.parameters(), 
                                     self.projection_k.parameters()):
            param_k.data.copy_(param_q.data)
    
    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        """Momentum update: key = m * key + (1-m) * query"""
        # Backbone
        for param_q, param_k in zip(self.backbone_q.parameters(), 
                                     self.backbone_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)
        
        # Norm
        for param_q, param_k in zip(self.norm_q.parameters(), 
                                     self.norm_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)
        
        # IF Module
        for param_q, param_k in zip(self.if_module_q.parameters(), 
                                     self.if_module_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)
        
        # Projection
        for param_q, param_k in zip(self.projection_q.parameters(), 
                                     self.projection_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)
    
    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        """Update queue with new keys"""
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)
        
        # Replace oldest entries in queue
        if ptr + batch_size <= self.K:
            self.queue[:, ptr:ptr + batch_size] = keys.T
        else:
            # Wrap around
            remaining = self.K - ptr
            self.queue[:, ptr:] = keys[:remaining].T
            self.queue[:, :batch_size - remaining] = keys[remaining:].T
        
        ptr = (ptr + batch_size) % self.K
        self.queue_ptr[0] = ptr
    
    def forward(self, im_q, im_k, training=True):
        """
        Args:
            im_q: Query images [B, 3, 32, 32]
            im_k: Key images [B, 3, 32, 32]
        
        Returns:
            dict with logits, labels, losses
        """
        # ========== Query Forward ==========
        h_q = self.backbone_q(im_q)
        h_q = self.norm_q(h_q)
        f_q, entropy_loss, rate_q = self.if_module_q(h_q, training=training)
        q = self.projection_q(f_q)
        q = F.normalize(q, dim=1)  # [B, dim]
        
        # ========== Key Forward (no grad) ==========
        with torch.no_grad():
            if training:
                self._momentum_update_key_encoder()
            
            h_k = self.backbone_k(im_k)
            h_k = self.norm_k(h_k)
            f_k, _, _ = self.if_module_k(h_k, training=False)
            k = self.projection_k(f_k)
            k = F.normalize(k, dim=1)  # [B, dim]
        
        # ========== Contrastive Logits ==========
        # Positive: [B, 1]
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        
        # Negative: [B, K]
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])
        
        # Concat: [B, 1+K]
        logits = torch.cat([l_pos, l_neg], dim=1)
        logits /= self.T
        
        # Labels: positive is at index 0
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=im_q.device)
        
        # Update queue
        if training:
            self._dequeue_and_enqueue(k)
        
        return {
            'logits': logits,
            'labels': labels,
            'entropy_loss': entropy_loss,
            'rate': rate_q,
            'q': q,
            'k': k
        }