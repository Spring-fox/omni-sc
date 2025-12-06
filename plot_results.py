import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

sns.set_style("whitegrid")
plt.rcParams['font.size'] = 12
plt.rcParams['figure.figsize'] = (16, 10)

def plot_all_results():
    """Generate all plots"""
    
    # Load results
    with open('results/our_history.json', 'r') as f:
        our_history = json.load(f)
    
    with open('results/balle_history.json', 'r') as f:
        balle_history = json.load(f)
    
    with open('results/evaluation_results.json', 'r') as f:
        eval_results = json.load(f)
    
    fig = plt.figure(figsize=(16, 10))
    
    # ========== Plot 1: Training Curves ==========
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(our_history['epoch'], our_history['train_acc'], 
            'b-o', label='Our Method - Train', linewidth=2, markersize=6)
    ax1.plot(our_history['epoch'], our_history['test_acc'], 
            'b--s', label='Our Method - Test', linewidth=2, markersize=6)
    ax1.plot(balle_history['epoch'], balle_history['train_acc'], 
            'r-o', label='Ballé - Train', linewidth=2, markersize=6)
    ax1.plot(balle_history['epoch'], balle_history['test_acc'], 
            'r--s', label='Ballé - Test', linewidth=2, markersize=6)
    ax1.set_xlabel('Epoch', fontweight='bold')
    ax1.set_ylabel('Accuracy (%)', fontweight='bold')
    ax1.set_title('Training Progress Comparison', fontweight='bold', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # ========== Plot 2: Rate Evolution ==========
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(our_history['epoch'], our_history['rate'], 
            'g-^', label='Our Method', linewidth=2, markersize=8)
    ax2.plot(balle_history['epoch'], balle_history['rate'], 
            'orange', marker='v', label='Ballé', linewidth=2, markersize=8)
    ax2.set_xlabel('Epoch', fontweight='bold')
    ax2.set_ylabel('Rate', fontweight='bold')
    ax2.set_title('Compression Rate Evolution', fontweight='bold', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # ========== Plot 3: Final Test Accuracy ==========
    ax3 = plt.subplot(2, 3, 3)
    methods = ['Our Method', 'Ballé', 'JPEG-50']
    accuracies = [
        our_history['test_acc'][-1],
        balle_history['test_acc'][-1],
        next(r['accuracy'] for r in eval_results['jpeg'] if r['quality']==50)
    ]
    colors = ['#2E86AB', '#A23B72', '#F18F01']
    bars = ax3.bar(methods, accuracies, color=colors, edgecolor='black', linewidth=1.5)
    ax3.set_ylabel('Test Accuracy (%)', fontweight='bold')
    ax3.set_title('Final Performance Comparison', fontweight='bold', fontsize=14)
    ax3.set_ylim([min(accuracies)-5, 100])
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.2f}%', ha='center', va='bottom', fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # ========== Plot 4: Rate-Distortion Curve ==========
    ax4 = plt.subplot(2, 3, 4)
    
    # Our method
    our_rates = [r['rate'] for r in eval_results['our_method']]
    our_accs = [r['accuracy'] for r in eval_results['our_method']]
    ax4.plot(our_rates, our_accs, 'bo-', linewidth=3, markersize=10, 
            label='Our Method (IF + Codec)', markeredgecolor='darkblue', 
            markeredgewidth=2)
    
    # JPEG
    jpeg_rates = [r['approx_rate'] for r in eval_results['jpeg']]
    jpeg_accs = [r['accuracy'] for r in eval_results['jpeg']]
    ax4.plot(jpeg_rates, jpeg_accs, 'r^--', linewidth=2, markersize=10, 
            label='JPEG Baseline', markeredgecolor='darkred', 
            markeredgewidth=2)
    
    # Ballé (single point from training)
    balle_rate = balle_history['rate'][-1]
    balle_acc = balle_history['test_acc'][-1]
    ax4.plot([balle_rate], [balle_acc], 'gs', markersize=15, 
            label='Ballé 2018', markeredgecolor='darkgreen', 
            markeredgewidth=2)
    
    ax4.set_xlabel('Rate (normalized)', fontweight='bold')
    ax4.set_ylabel('Accuracy (%)', fontweight='bold')
    ax4.set_title('Rate-Distortion Performance', fontweight='bold', fontsize=14)
    ax4.legend(fontsize=10, loc='lower right')
    ax4.grid(True, alpha=0.3)
    
    # ========== Plot 5: Compression Ratio Comparison ==========
    ax5 = plt.subplot(2, 3, 5)
    methods = ['Our Method', 'JPEG-50', 'Ballé']
    # Simulated compression ratios (inverse of rate)
    our_ratio = 1.0 / our_history['rate'][-1]
    jpeg_ratio = 1.0 / 0.5  # Approximate
    balle_ratio = 1.0 / balle_history['rate'][-1]
    
    ratios = [our_ratio, jpeg_ratio, balle_ratio]
    colors = ['#2E86AB', '#F18F01', '#A23B72']
    bars = ax5.barh(methods, ratios, color=colors, edgecolor='black', linewidth=1.5)
    ax5.set_xlabel('Compression Ratio (higher is better)', fontweight='bold')
    ax5.set_title('Compression Efficiency', fontweight='bold', fontsize=14)
    ax5.grid(True, alpha=0.3, axis='x')
    
    # ========== Plot 6: Accuracy vs Compression Trade-off ==========
    ax6 = plt.subplot(2, 3, 6)
    
    # Scatter plot
    x_data = [our_ratio, jpeg_ratio, balle_ratio]
    y_data = [our_history['test_acc'][-1], 
              next(r['accuracy'] for r in eval_results['jpeg'] if r['quality']==50),
              balle_history['test_acc'][-1]]
    labels = ['Our Method', 'JPEG-50', 'Ballé']
    colors = ['#2E86AB', '#F18F01', '#A23B72']
    
    for x, y, label, color in zip(x_data, y_data, labels, colors):
        ax6.scatter(x, y, s=300, c=color, edgecolors='black', 
                   linewidth=2, alpha=0.8, label=label)
        ax6.annotate(label, (x, y), xytext=(10, 10), 
                    textcoords='offset points', fontsize=10, 
                    fontweight='bold')
    
    ax6.set_xlabel('Compression Ratio', fontweight='bold')
    ax6.set_ylabel('Accuracy (%)', fontweight='bold')
    ax6.set_title('Accuracy vs Compression Trade-off', 
                 fontweight='bold', fontsize=14)
    ax6.grid(True, alpha=0.3)
    
    # Add diagonal reference line (higher is better)
    ax6.plot([min(x_data)*0.9, max(x_data)*1.1], 
            [min(y_data)*0.98, max(y_data)*1.02], 
            'k--', alpha=0.3, linewidth=1)
    
    plt.tight_layout()
    plt.savefig('results/complete_results.png', dpi=300, bbox_inches='tight')
    print("\n✓ Plots saved to results/complete_results.png")
    plt.show()
    
    # ========== Print Summary Table ==========
    print("\n" + "="*70)
    print("FINAL RESULTS SUMMARY")
    print("="*70)
    print(f"{'Method':<20} {'Test Acc (%)':<15} {'Rate':<15} {'Comp. Ratio':<15}")
    print("-"*70)
    print(f"{'Our Method':<20} {our_history['test_acc'][-1]:<15.2f} "
          f"{our_history['rate'][-1]:<15.4f} {our_ratio:<15.2f}")
    print(f"{'Ballé 2018':<20} {balle_history['test_acc'][-1]:<15.2f} "
          f"{balle_history['rate'][-1]:<15.4f} {balle_ratio:<15.2f}")
    
    for jpeg_res in eval_results['jpeg']:
        if jpeg_res['quality'] in [30, 50, 70]:
            ratio = 1.0 / jpeg_res['approx_rate']
            print(f"{'JPEG-'+str(jpeg_res['quality']):<20} "
                  f"{jpeg_res['accuracy']:<15.2f} "
                  f"{jpeg_res['approx_rate']:<15.4f} {ratio:<15.2f}")
    print("="*70)


if __name__ == "__main__":
    plot_all_results()