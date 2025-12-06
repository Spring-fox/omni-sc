import torch
import json
from models import *
from utils.dataset import get_cifar10_loaders
from utils.metrics import AverageMeter, calculate_accuracy
from tqdm import tqdm

def evaluate_jpeg_baseline(quality_levels=[10, 30, 50, 70, 90]):
    """Evaluate JPEG baseline"""
    print("\nEvaluating JPEG Baseline...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _, _, test_loader = get_cifar10_loaders(batch_size=64)
    
    # Load a pretrained classifier
    classifier = models.resnet18(pretrained=False)
    classifier.fc = nn.Linear(512, 10)
    classifier.load_state_dict(
        torch.load('checkpoints/our_method_best.pth', map_location='cpu'),
        strict=False
    )
    classifier = classifier.to(device)
    classifier.eval()
    
    results = []
    
    for quality in quality_levels:
        jpeg = JPEGBaseline(quality=quality)
        accs = AverageMeter()
        
        with torch.no_grad():
            for images, labels in tqdm(test_loader, desc=f"JPEG-{quality}"):
                images, labels = images.to(device), labels.to(device)
                
                # Apply JPEG compression
                images_compressed = jpeg.compress_decompress(images)
                
                # Classify
                logits = classifier(images_compressed)
                acc = calculate_accuracy(logits, labels)
                accs.update(acc, images.size(0))
        
        print(f"JPEG-{quality}: Accuracy = {accs.avg:.2f}%")
        results.append({
            'quality': quality,
            'accuracy': accs.avg,
            'approx_rate': quality / 100.0  # Approximate
        })
    
    return results


def evaluate_rate_distortion(model, test_loader, quantization_scales, 
                            device='cuda'):
    """Evaluate R-D performance"""
    model.eval()
    results = []
    
    for scale in quantization_scales:
        accs = AverageMeter()
        rates = AverageMeter()
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                
                # Forward with different quantization
                outputs = model(images, training=False, quantize=True)
                
                acc = calculate_accuracy(outputs['logits'], labels)
                rate = (outputs['rate_if'] + outputs['rate_codec']).item()
                
                accs.update(acc, images.size(0))
                rates.update(rate, images.size(0))
        
        print(f"Scale {scale}: Acc={accs.avg:.2f}%, Rate={rates.avg:.4f}")
        results.append({
            'scale': scale,
            'accuracy': accs.avg,
            'rate': rates.avg
        })
    
    return results


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load data
    _, _, test_loader = get_cifar10_loaders(batch_size=64)
    
    # Load our model
    print("\nLoading our model...")
    our_model = OurFramework(skip_cyclegan=True).to(device)
    our_model.load_state_dict(torch.load('checkpoints/our_method_best.pth'))
    
    # Evaluate our method at different rates
    print("\nEvaluating our method...")
    our_rd = evaluate_rate_distortion(
        our_model, test_loader, 
        quantization_scales=[0.5, 1.0, 1.5, 2.0], 
        device=device
    )
    
    # Evaluate JPEG
    jpeg_results = evaluate_jpeg_baseline()
    
    # Save results
    all_results = {
        'our_method': our_rd,
        'jpeg': jpeg_results
    }
    
    with open('results/evaluation_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print("\n✓ Evaluation completed!")
    print("Results saved to results/evaluation_results.json")