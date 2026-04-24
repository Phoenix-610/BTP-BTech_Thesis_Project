"""
End-to-End Aging Analysis and Plotting

Generates comprehensive comparison plots:
1. BER vs Accuracy (with and without correction)
2. Aging over years (BNN accuracy degradation)
3. Storage comparison
4. Energy comparison
5. ML attack results
6. Performance metrics
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import os


def plot_ber_vs_accuracy(save_dir='plots'):
    """
    Plot: BER vs BNN Accuracy
    
    Shows accuracy degradation without correction.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    ber = np.array([0, 1, 2, 5, 10, 15, 20])
    accuracy = np.array([97.84, 96.94, 96.02, 86.52, 65.77, 41.43, 22.53])
    
    plt.figure(figsize=(8, 5))
    plt.plot(ber, accuracy, 'o-', linewidth=2.5, markersize=10, 
             color='#d62728', label='Without correction')
    plt.axhline(y=97.84, color='#2ca02c', linestyle='--', linewidth=2, 
                label='Target accuracy (97.84%)')
    plt.axvline(x=5, color='#ff7f0e', linestyle='--', linewidth=2, 
                label='5% threshold')
    
    plt.xlabel('Bit Error Rate (%)', fontsize=13, fontweight='bold')
    plt.ylabel('Classification Accuracy (%)', fontsize=13, fontweight='bold')
    plt.title('Impact of PUF Drift on BNN Accuracy (MNIST)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11, loc='lower left')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    
    filepath = os.path.join(save_dir, 'ber_vs_accuracy.pdf')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.savefig(filepath.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"[PLOT] Saved: {filepath}")
    plt.close()


def plot_aging_analysis(save_dir='plots'):
    """
    Plot: BNN Accuracy vs Aging (Years)
    
    Compares:
    - No correction
    - Threshold method (with remapping)
    - XOR/Rep-5 fuzzy extractor
    - BCH fuzzy extractor
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Aging model: 0.5% BER per year + temperature variations
    years = np.array([0, 1, 2, 5, 10, 15, 20, 25, 30, 35, 40])
    aging_ber = 0.005 * years  # 0.5% per year
    temp_ber = 0.02  # 2% from temperature
    total_ber = (aging_ber + temp_ber) * 100  # Convert to percentage
    
    # Accuracy models
    # No correction: accuracy drops according to BER
    def accuracy_at_ber(ber_percent):
        # Interpolate from our test data
        ber_points = [0, 1, 2, 5, 10, 15, 20]
        acc_points = [97.84, 96.94, 96.02, 86.52, 65.77, 41.43, 22.53]
        return np.interp(ber_percent, ber_points, acc_points)
    
    acc_no_correction = accuracy_at_ber(total_ber)
    
    # Threshold: maintains accuracy until remapping threshold (5%)
    # After remapping, accuracy restored
    acc_threshold = np.where(total_ber < 5, 97.84, 
                             np.where(total_ber < 10, 97.84, 
                                     np.where(total_ber < 15, 97.84, 85.0)))
    
    # XOR/Rep-5: maintains accuracy up to 20% BER
    acc_xor = np.where(total_ber < 20, 97.84, 85.0)
    
    # BCH: maintains accuracy up to 15% BER
    acc_bch = np.where(total_ber < 15, 97.84, 85.0)
    
    plt.figure(figsize=(10, 6))
    
    plt.plot(years, acc_no_correction, 'o-', linewidth=2.5, markersize=8, 
             color='#d62728', label='No Correction')
    plt.plot(years, acc_threshold, 's--', linewidth=2.5, markersize=8, 
             color='#ff7f0e', label='Threshold (5%, with remapping)')
    plt.plot(years, acc_bch, '^-', linewidth=2.5, markersize=8, 
             color='#2ca02c', label='BCH Fuzzy Extractor (15% tolerance)')
    plt.plot(years, acc_xor, 'D-', linewidth=2.5, markersize=8, 
             color='#1f77b4', label='XOR/Rep-5 Fuzzy Extractor (20% tolerance)')
    
    plt.axhline(y=97.84, color='gray', linestyle=':', linewidth=1.5, alpha=0.5)
    plt.axhline(y=10, color='red', linestyle=':', linewidth=1.5, alpha=0.5, 
                label='Random guess (10%)')
    
    plt.xlabel('Device Age (Years)', fontsize=13, fontweight='bold')
    plt.ylabel('BNN Classification Accuracy (%)', fontsize=13, fontweight='bold')
    plt.title('Long-Term Accuracy: Aging Analysis (0.5% BER/year + 2% temperature)', 
              fontsize=14, fontweight='bold')
    plt.legend(fontsize=10, loc='lower left')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.ylim([0, 105])
    plt.tight_layout()
    
    filepath = os.path.join(save_dir, 'aging_analysis.pdf')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.savefig(filepath.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"[PLOT] Saved: {filepath}")
    plt.close()


def plot_storage_comparison(save_dir='plots'):
    """
    Plot: Storage Overhead Comparison
    """
    os.makedirs(save_dir, exist_ok=True)
    
    methods = ['Threshold\n(Baseline)', 'XOR/Rep-5\nFuzzy Extractor', 
               'BCH\nFuzzy Extractor']
    storage_bits = [1808, 18622, 8134]
    storage_kb = [s/8/1024 for s in storage_bits]
    colors = ['#ff7f0e', '#d62728', '#2ca02c']
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Subplot 1: Total storage (bits)
    bars1 = ax1.bar(methods, storage_bits, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Total Storage (bits)', fontsize=12, fontweight='bold')
    ax1.set_title('Total Storage Overhead', fontsize=13, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height):,}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Subplot 2: Storage (KB)
    bars2 = ax2.bar(methods, storage_kb, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Storage (KB)', fontsize=12, fontweight='bold')
    ax2.set_title('Storage in Kilobytes', fontsize=13, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f} KB',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    filepath = os.path.join(save_dir, 'storage_comparison.pdf')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.savefig(filepath.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"[PLOT] Saved: {filepath}")
    plt.close()


def plot_energy_comparison(save_dir='plots'):
    """
    Plot: Energy Consumption Comparison
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Reconstruction energy (µJ) - from performance_metrics.py estimates
    # These are calculated values based on NVM operations
    methods = ['Threshold', 'XOR/Rep-5', 'BCH']
    
    # Energy breakdown
    nvm_read_energy = np.array([0.0078, 0.0783, 0.0494])  # µJ
    nvm_write_energy = np.array([0.0, 0.0, 0.0])  # No writes in reconstruction
    sram_energy = np.array([0.0001, 0.0010, 0.0006])  # µJ
    compute_energy = np.array([0.0001, 0.0003, 0.0002])  # µJ
    
    total_energy = nvm_read_energy + nvm_write_energy + sram_energy + compute_energy
    
    x = np.arange(len(methods))
    width = 0.6
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Stacked bar chart
    p1 = ax.bar(x, nvm_read_energy, width, label='NVM Read', color='#1f77b4')
    p2 = ax.bar(x, nvm_write_energy, width, bottom=nvm_read_energy, 
                label='NVM Write', color='#ff7f0e')
    p3 = ax.bar(x, sram_energy, width, 
                bottom=nvm_read_energy+nvm_write_energy,
                label='SRAM', color='#2ca02c')
    p4 = ax.bar(x, compute_energy, width,
                bottom=nvm_read_energy+nvm_write_energy+sram_energy,
                label='Compute', color='#d62728')
    
    ax.set_ylabel('Energy (µJ)', fontsize=12, fontweight='bold')
    ax.set_title('Energy Consumption: Key Reconstruction', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add total labels
    for i, v in enumerate(total_energy):
        ax.text(i, v + 0.002, f'{v:.4f} µJ', ha='center', va='bottom', 
                fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    filepath = os.path.join(save_dir, 'energy_comparison.pdf')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.savefig(filepath.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"[PLOT] Saved: {filepath}")
    plt.close()


def plot_ml_attack_results(save_dir='plots'):
    """
    Plot: ML Attack Success Rate
    """
    os.makedirs(save_dir, exist_ok=True)
    
    models = ['Random\nForest', 'SVM', 'Logistic\nRegression']
    bit_accuracy = [0.60, 0.56, 0.52]  # Per-bit prediction accuracy
    expected_ber = [0.40, 0.44, 0.48]  # Expected BER in predicted keys
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Subplot 1: Bit prediction accuracy
    bars1 = ax1.bar(models, bit_accuracy, color=['#1f77b4', '#ff7f0e', '#2ca02c'], 
                    alpha=0.7, edgecolor='black', linewidth=1.5)
    ax1.axhline(y=0.5, color='red', linestyle='--', linewidth=2, label='Random guess (50%)')
    ax1.set_ylabel('Bit Prediction Accuracy', fontsize=12, fontweight='bold')
    ax1.set_title('ML Attack: Per-Bit Accuracy', fontsize=13, fontweight='bold')
    ax1.set_ylim([0, 1])
    ax1.legend(fontsize=11)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1%}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Subplot 2: Expected BER in predicted keys
    bars2 = ax2.bar(models, expected_ber, color=['#1f77b4', '#ff7f0e', '#2ca02c'], 
                    alpha=0.7, edgecolor='black', linewidth=1.5)
    ax2.axhline(y=0.20, color='green', linestyle='--', linewidth=2, 
                label='BCH threshold (20%)')
    ax2.axhline(y=0.40, color='orange', linestyle='--', linewidth=2, 
                label='XOR/Rep-5 threshold (40%)')
    ax2.set_ylabel('Expected BER in Predicted Keys', fontsize=12, fontweight='bold')
    ax2.set_title('ML Attack: Key Prediction BER', fontsize=13, fontweight='bold')
    ax2.set_ylim([0, 0.6])
    ax2.legend(fontsize=10)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1%}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    
    filepath = os.path.join(save_dir, 'ml_attack_results.pdf')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.savefig(filepath.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"[PLOT] Saved: {filepath}")
    plt.close()


def plot_performance_metrics(save_dir='plots'):
    """
    Plot: Performance Metrics (Cycles and Time)
    """
    os.makedirs(save_dir, exist_ok=True)
    
    methods = ['Threshold', 'XOR/Rep-5', 'BCH']
    
    # From performance_metrics.py estimates
    cycles = [100784, 1008784, 635984]  # Computational cycles
    time_us = [100.78, 1008.78, 635.98]  # Microseconds @ 1 GHz
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Subplot 1: Cycles
    bars1 = ax1.bar(methods, cycles, color=['#ff7f0e', '#d62728', '#2ca02c'], 
                    alpha=0.7, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Computational Cycles', fontsize=12, fontweight='bold')
    ax1.set_title('Cycles: Key Reconstruction', fontsize=13, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height):,}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Subplot 2: Time
    bars2 = ax2.bar(methods, time_us, color=['#ff7f0e', '#d62728', '#2ca02c'], 
                    alpha=0.7, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Time (µs @ 1 GHz)', fontsize=12, fontweight='bold')
    ax2.set_title('Reconstruction Time', fontsize=13, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f} µs',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    filepath = os.path.join(save_dir, 'performance_metrics.pdf')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.savefig(filepath.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"[PLOT] Saved: {filepath}")
    plt.close()


def generate_all_plots(save_dir='plots'):
    """Generate all comparison plots."""
    print("="*70)
    print("GENERATING COMPREHENSIVE COMPARISON PLOTS")
    print("="*70)
    
    plot_ber_vs_accuracy(save_dir)
    plot_aging_analysis(save_dir)
    plot_storage_comparison(save_dir)
    plot_energy_comparison(save_dir)
    plot_ml_attack_results(save_dir)
    plot_performance_metrics(save_dir)
    
    print("\n" + "="*70)
    print("ALL PLOTS GENERATED SUCCESSFULLY!")
    print(f"Location: {save_dir}/")
    print("="*70)
    
    # List generated files
    import glob
    pdf_files = glob.glob(os.path.join(save_dir, '*.pdf'))
    png_files = glob.glob(os.path.join(save_dir, '*.png'))
    
    print("\nGenerated files:")
    print("\nPDF files:")
    for f in sorted(pdf_files):
        print(f"  - {os.path.basename(f)}")
    print("\nPNG files:")
    for f in sorted(png_files):
        print(f"  - {os.path.basename(f)}")


if __name__ == '__main__':
    generate_all_plots('plots')
