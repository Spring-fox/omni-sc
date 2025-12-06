import torch
import numpy as np

def calculate_accuracy(outputs, labels):
    """Calculate classification accuracy"""
    _, predicted = torch.max(outputs, 1)
    correct = (predicted == labels).sum().item()
    total = labels.size(0)
    return 100.0 * correct / total


def calculate_bpp(rate, image_size):
    """Calculate bits per pixel"""
    H, W = image_size
    return rate / (H * W)


class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def infonce_loss(query, key_pos, key_neg, temperature=0.2):
    """InfoNCE contrastive loss"""
    # Positive logits
    l_pos = torch.einsum('nc,nc->n', [query, key_pos]).unsqueeze(-1)
    
    # Negative logits
    l_neg = torch.einsum('nc,ck->nk', [query, key_neg.T])
    
    # Logits: [N, 1+K]
    logits = torch.cat([l_pos, l_neg], dim=1)
    logits /= temperature
    
    # Labels: positives are the 0-th
    labels = torch.zeros(logits.shape[0], dtype=torch.long).to(query.device)
    
    loss = torch.nn.functional.cross_entropy(logits, labels)
    return loss