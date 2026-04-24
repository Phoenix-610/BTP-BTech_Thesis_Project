"""
PUF Stability Experiment - CORRECTED VERSION

Models the CORRECT scenario:
1. W* programmed with golden_key at deployment
2. PUF drifts → reconstruction gives noisy_key
3. Legitimate user tries to recover using noisy_key
4. Where golden != noisy → inference errors

Run from: bnn-memristor-security/puf-stability/
Requires: ../models/bnn_weights.npz and ../models/bn_params.npz
"""

import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os, sys, time
import matplotlib.pyplot as plt

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.puf_noisy import NoisyPUFKeyManager, compute_bit_error_rate
from utils.error_correction import (
    RepetitionCode, ThresholdErrorCorrection, AdaptiveKeyManager
)


# ═════════════════════════════════════════════════════════════════════════════
# BNN INFERENCE (Standalone)
# ═════════════════════════════════════════════════════════════════════════════

def sign_np(x):
    s = np.sign(x)
    s[s == 0] = 1
    return s


def apply_bn(z, bp, binarize=True):
    """Apply batch normalization: (z-mu)/sqrt(var+eps)*gamma + beta"""
    out = (z - bp['mu']) / np.sqrt(bp['var'] + bp['eps']) * bp['gamma'] + bp['beta']
    return sign_np(out) if binarize else out


BINARIZE = {'fc1': True, 'fc2': True, 'fc3': False}


def forward_layer(x, W, bp, name):
    """Forward pass through one layer"""
    z = x @ W.T
    return apply_bn(z, bp, binarize=BINARIZE[name])


def baseline_forward(x_batch, weights, bn_params):
    """Clean BNN forward (no security)"""
    x = sign_np(x_batch)
    for name in ['fc1', 'fc2', 'fc3']:
        x = forward_layer(x, weights[name], bn_params[name], name)
    return x


def accuracy(logits, y):
    """Compute classification accuracy"""
    return 100. * np.mean(np.argmax(logits, axis=1) == y)


# ═════════════════════════════════════════════════════════════════════════════
# LEGITIMATE USER MODELS (with PUF key drift)
# ═════════════════════════════════════════════════════════════════════════════

def legitimate_user_row_inversion(x_batch, weights, bn_params, 
                                 golden_keys, noisy_keys, tlayers):
    """
    Row Inversion with drifted PUF key.
    
    Scenario:
    1. At deployment: W* programmed with golden_key (columns flipped)
    2. At inference: PUF drifts → user gets noisy_key
    3. User flips inputs X using noisy_key (tries to recover)
    4. MVM: W* @ X
    5. Columns where golden[j] XOR noisy[j] = 1 → WRONG result
    
    Expected: As BER increases, more columns have mismatched keys → accuracy degrades
    """
    x = sign_np(x_batch.copy())
    for name in ['fc1', 'fc2', 'fc3']:
        W = weights[name].copy()
        
        if name in tlayers:
            # Step 1: W* has columns flipped where golden_key=1 (deployment)
            golden = golden_keys[name]
            W[:, golden==1] = -W[:, golden==1]
            
            # Step 2: User flips inputs where noisy_key=1 (inference with drift)
            noisy = noisy_keys[name]
            x[:, noisy==1] = -x[:, noisy==1]
            
            # Step 3: MVM with W* @ X
            # If golden[j]=1 and noisy[j]=0: W*[:,j] is -W[:,j] but X[j] not flipped → WRONG
            # If golden[j]=0 and noisy[j]=1: W*[:,j] is W[:,j] but X[j] IS flipped → WRONG
        
        x = forward_layer(x, W, bn_params[name], name)
    return x


def legitimate_user_column_inversion(x_batch, weights, bn_params,
                                     golden_keys, noisy_keys, tlayers):
    """
    Column Inversion with drifted PUF key.
    
    Scenario:
    1. W* has rows flipped where golden_key=1
    2. User XORs outputs with noisy_key (tries to recover)
    3. Rows where golden[k] XOR noisy[k] = 1 → output bit WRONG
    """
    x = sign_np(x_batch.copy())
    for name in ['fc1', 'fc2', 'fc3']:
        W = weights[name].copy()
        
        if name in tlayers:
            # W* has rows flipped where golden_key=1
            golden = golden_keys[name]
            W[golden==1] = -W[golden==1]
        
        # Forward pass with W*
        x = forward_layer(x, W, bn_params[name], name)
        
        if name in tlayers:
            # User XORs with noisy_key (tries to recover)
            noisy = noisy_keys[name]
            x[:, noisy==1] = -x[:, noisy==1]
            
            # If golden[k] != noisy[k]: output[k] has wrong sign
    
    return x


def legitimate_user_swapping(x_batch, weights, bn_params,
                             golden_keys, noisy_keys, tlayers):
    """
    Swapping with drifted PUF key.
    
    Scenario:
    1. W* has pairs swapped according to golden_key
    2. User swaps outputs back using noisy_key
    3. Pairs where golden[k] != noisy[k] → scrambled
    """
    x = sign_np(x_batch.copy())
    for name in ['fc1', 'fc2', 'fc3']:
        W = weights[name].copy()
        bp = {k: v.copy() if isinstance(v, np.ndarray) else v
              for k, v in bn_params[name].items()}
        
        if name in tlayers:
            # W* has pairs swapped where golden_key=1
            golden = golden_keys[name]
            out_size = W.shape[0]
            for i in range(0, out_size - 1, 2):
                ki = i // 2
                if ki < len(golden) and golden[ki] == 1:
                    W[[i, i+1]] = W[[i+1, i]]
                    for arr in ['gamma', 'beta', 'mu', 'var']:
                        bp[arr][[i, i+1]] = bp[arr][[i+1, i]]
        
        # Forward pass with W*
        z = x @ W.T
        x = apply_bn(z, bp, binarize=BINARIZE[name])
        
        if name in tlayers:
            # User swaps back using noisy_key
            noisy = noisy_keys[name]
            out_size = x.shape[1]
            for i in range(0, out_size - 1, 2):
                ki = i // 2
                if ki < len(noisy) and noisy[ki] == 1:
                    x[:, [i, i+1]] = x[:, [i+1, i]]
    
    return x


def evaluate_with_drift(x_all, y_all, weights, bn_params, method, 
                       golden_keys, noisy_keys, tlayers):
    """Evaluate accuracy with drifted PUF keys."""
    if not tlayers:
        return accuracy(baseline_forward(x_all, weights, bn_params), y_all)
    
    fn = {
        'row_inversion': legitimate_user_row_inversion,
        'column_inversion': legitimate_user_column_inversion,
        'swapping': legitimate_user_swapping
    }[method]
    
    return accuracy(fn(x_all, weights, bn_params, golden_keys, noisy_keys, tlayers), y_all)


# ═════════════════════════════════════════════════════════════════════════════
# DATA & WEIGHT LOADING
# ═════════════════════════════════════════════════════════════════════════════

def load_test_data():
    """Load MNIST test set (all 10,000 samples)"""
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    ds = datasets.MNIST('../01_paper_implementation/data', train=False, download=True, transform=tf)
    ld = DataLoader(ds, batch_size=10000, shuffle=False)
    imgs, labs = next(iter(ld))
    return imgs.numpy().reshape(-1, 784), labs.numpy()


def load_weights_and_bn():
    """Load pre-trained BNN weights and batch norm parameters"""
    possible_paths = ['../01_paper_implementation/models', 'models', '../../bnn-memristor-security/models']
    
    weights_path = None
    for path in possible_paths:
        if os.path.exists(os.path.join(path, 'bnn_weights.npz')):
            weights_path = path
            break
    
    if weights_path is None:
        raise FileNotFoundError(
            "Could not find models/bnn_weights.npz!\n"
            "Please run:  cd ../  && python train_bnn.py  first"
        )
    
    W = np.load(os.path.join(weights_path, 'bnn_weights.npz'))
    B = np.load(os.path.join(weights_path, 'bn_params.npz'))
    
    weights = {k: W[k] for k in ['fc1', 'fc2', 'fc3']}
    bn_params = {}
    for l in ['fc1', 'fc2', 'fc3']:
        bn_params[l] = dict(
            gamma = B[f'{l}_gamma'].copy(),
            beta  = B[f'{l}_beta'].copy(),
            mu    = B[f'{l}_mu'].copy(),
            var   = B[f'{l}_var'].copy(),
            eps   = float(B['epsilon'])
        )
    
    print(f"  Loaded weights from: {weights_path}/")
    return weights, bn_params


def key_len(method, weights, layer):
    """Get PUF key length for a layer and security method"""
    out_f, in_f = weights[layer].shape
    if method == 'row_inversion':    return in_f
    if method == 'column_inversion': return out_f
    if method == 'swapping':         return out_f // 2
    return 0


# ═════════════════════════════════════════════════════════════════════════════
# EXPERIMENTS
# ═════════════════════════════════════════════════════════════════════════════

def experiment_1_ber_impact(x_all, y_all, weights, bn_params, method='row_inversion'):
    """
    Experiment 1: Impact of BER on inference accuracy (no error correction).
    """
    print(f"\n{'='*70}")
    print(f"Experiment 1: BER Impact on {method.upper()}")
    print(f"{'='*70}\n")
    
    ber_levels = [0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
    layers = ['fc1', 'fc2', 'fc3']
    num_trials = 5
    
    results = {}
    
    for ber in ber_levels:
        print(f"  Testing BER = {ber:.0%} ...")
        accs = []
        
        for trial in range(num_trials):
            puf = NoisyPUFKeyManager(seed=trial * 137 + 1)
            
            # Enrollment keys (0% BER) - these are used to program W*
            golden_keys = {l: puf.enroll(f'{l}_{trial}', 
                                         key_len(method, weights, l))
                          for l in layers}
            
            # Reconstruction keys (with BER) - user gets these at inference
            noisy_keys = {l: puf.reconstruct(f'{l}_{trial}', 
                                            key_len(method, weights, l), ber)
                         for l in layers}
            
            # Evaluate with drifted keys
            acc = evaluate_with_drift(x_all, y_all, weights, bn_params,
                                     method, golden_keys, noisy_keys, layers)
            accs.append(acc)
        
        avg_acc = np.mean(accs)
        std_acc = np.std(accs)
        results[ber] = (avg_acc, std_acc)
        print(f"    Accuracy: {avg_acc:.2f}% ± {std_acc:.2f}%")
    
    return results


def experiment_2_error_correction(x_all, y_all, weights, bn_params, method='row_inversion'):
    """
    Experiment 2: Error correction effectiveness.
    """
    print(f"\n{'='*70}")
    print(f"Experiment 2: Error Correction for {method.upper()}")
    print(f"{'='*70}\n")
    
    ber_levels = [0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
    layers = ['fc1', 'fc2', 'fc3']
    num_trials = 5
    
    strategies = {
        'no_correction': {'type': 'none'},
        'repetition_3': {'type': 'repetition', 'repetitions': 3},
        'repetition_5': {'type': 'repetition', 'repetitions': 5},
        'threshold_5pct': {'type': 'threshold', 'tolerance': 0.05},
    }
    
    results = {s: {} for s in strategies}
    remap_counts = {s: {} for s in strategies}
    
    for ber in ber_levels:
        print(f"  Testing BER = {ber:.0%} ...")
        
        for strategy_name, config in strategies.items():
            accs = []
            remaps = []
            
            for trial in range(num_trials):
                puf = NoisyPUFKeyManager(seed=trial * 137 + 1)
                
                # Initialize key manager
                if config['type'] == 'repetition':
                    key_mgr = AdaptiveKeyManager('repetition', 
                                                 repetitions=config['repetitions'])
                elif config['type'] == 'threshold':
                    key_mgr = AdaptiveKeyManager('threshold',
                                                 tolerance_threshold=config['tolerance'])
                else:
                    key_mgr = AdaptiveKeyManager('none')
                
                # Enrollment - these are the keys used to program W*
                deployed_keys = {}  # Currently deployed keys (start with golden)
                for l in layers:
                    kl = key_len(method, weights, l)
                    golden = puf.enroll(f'{l}_{trial}', kl)
                    key_mgr.enroll(l, golden)
                    deployed_keys[l] = golden  # W* programmed with these
                
                # Reconstruction with error correction
                inference_keys = {}  # Keys user thinks they have
                needed_remap = False
                
                for l in layers:
                    kl = key_len(method, weights, l)
                    noisy = puf.reconstruct(f'{l}_{trial}', kl, ber)
                    corrected, actual_ber, needs_remap = key_mgr.reconstruct(l, noisy)
                    
                    if needs_remap:
                        # Trigger remapping: reprogram W* with new key
                        key_mgr.trigger_remapping(l, noisy)
                        deployed_keys[l] = noisy  # W* now uses this key
                        inference_keys[l] = noisy  # User has this key
                        needed_remap = True
                    else:
                        # No remapping: use corrected key for inference
                        inference_keys[l] = corrected
                        # deployed_keys[l] stays as golden (W* unchanged)
                
                # Evaluate accuracy
                acc = evaluate_with_drift(x_all, y_all, weights, bn_params,
                                         method, deployed_keys, inference_keys, layers)
                accs.append(acc)
                remaps.append(1 if needed_remap else 0)
            
            avg_acc = np.mean(accs)
            std_acc = np.std(accs)
            remap_rate = np.mean(remaps)
            
            results[strategy_name][ber] = (avg_acc, std_acc)
            remap_counts[strategy_name][ber] = remap_rate
            
            print(f"    {strategy_name:<18}: acc={avg_acc:.2f}%±{std_acc:.2f}%, "
                  f"remap={remap_rate:.0%}")
    
    return results, remap_counts


def experiment_3_security_analysis(weights, method='row_inversion'):
    """
    Experiment 3: Security vs. Tolerance Trade-off.
    """
    print(f"\n{'='*70}")
    print(f"Experiment 3: Security Analysis for {method.upper()}")
    print(f"{'='*70}\n")
    
    layers = ['fc1', 'fc2', 'fc3']
    total_key_bits = sum(key_len(method, weights, l) for l in layers)
    
    print(f"  Base key length (all layers): {total_key_bits} bits")
    print(f"  Brute-force security: 2^{total_key_bits} ≈ 10^{total_key_bits*0.301:.0f}")
    
    tolerances = [0.0, 0.01, 0.05, 0.10, 0.20]
    
    print(f"\n  {'Tolerance':<12} {'Effective Key Space':<25} {'Security Impact'}")
    print(f"  {'-'*60}")
    
    for tol in tolerances:
        effective_bits = total_key_bits * (1 - tol)
        
        print(f"  {tol:>6.0%}       2^{effective_bits:.0f} ≈ 10^{effective_bits*0.301:.0f}    ", end='')
        
        if tol == 0:
            print("Baseline (no tolerance)")
        elif tol <= 0.05:
            print("Minimal impact (still infeasible)")
        elif tol <= 0.10:
            print("⚠️  Reduced but acceptable")
        else:
            print("❌  Significantly weakened")
    
    return total_key_bits, tolerances


# ═════════════════════════════════════════════════════════════════════════════
# PLOTTING
# ═════════════════════════════════════════════════════════════════════════════

def plot_ber_impact(results_dict, save_path):
    """Plot accuracy vs. BER"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = {'row_inversion': '#2E75B6', 'column_inversion': '#C55A11', 
              'swapping': '#70AD47'}
    
    for method, results in results_dict.items():
        bers = sorted(results.keys())
        means = [results[b][0] for b in bers]
        stds = [results[b][1] for b in bers]
        
        ax.errorbar([b*100 for b in bers], means, yerr=stds, 
                   marker='o', label=method.replace('_', ' ').title(),
                   color=colors.get(method, 'gray'), linewidth=2, markersize=8)
    
    ax.set_xlabel('Bit Error Rate (%)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Classification Accuracy (%)', fontsize=13, fontweight='bold')
    ax.set_title('Impact of PUF Bit Errors on Inference Accuracy', 
                 fontsize=15, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11)
    ax.set_ylim([0, 105])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {save_path}")


def plot_error_correction(results_dict, remap_dict, save_path):
    """Plot error correction effectiveness"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    colors = {'no_correction': '#A5A5A5', 'repetition_3': '#2E75B6', 
              'repetition_5': '#C55A11', 'threshold_5pct': '#70AD47'}
    
    # Plot 1: Accuracy vs. BER
    for strategy, results in results_dict.items():
        bers = sorted(results.keys())
        means = [results[b][0] for b in bers]
        stds = [results[b][1] for b in bers]
        
        ax1.errorbar([b*100 for b in bers], means, yerr=stds,
                    marker='o', label=strategy.replace('_', ' ').title(),
                    color=colors.get(strategy, 'gray'), linewidth=2, markersize=7)
    
    ax1.set_xlabel('Bit Error Rate (%)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Error Correction Effectiveness', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)
    ax1.set_ylim([0, 105])
    
    # Plot 2: Remapping frequency
    for strategy, remaps in remap_dict.items():
        if strategy == 'no_correction':
            continue
        bers = sorted(remaps.keys())
        rates = [remaps[b] * 100 for b in bers]
        
        ax2.plot([b*100 for b in bers], rates, marker='s',
                label=strategy.replace('_', ' ').title(),
                color=colors.get(strategy, 'gray'), linewidth=2, markersize=7)
    
    ax2.set_xlabel('Bit Error Rate (%)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Remapping Frequency (%)', fontsize=12, fontweight='bold')
    ax2.set_title('When Does Remapping Occur?', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=10)
    ax2.set_ylim([0, 105])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {save_path}")


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*70)
    print("  PUF STABILITY EXPERIMENT")
    print("  Research: Error Tolerance & Adaptive Key Management")
    print("="*70)
    
    # Load data and weights
    print("\nLoading test data and trained BNN ...")
    x_all, y_all = load_test_data()
    weights, bn_params = load_weights_and_bn()
    
    # Verify baseline
    baseline_acc = accuracy(baseline_forward(x_all, weights, bn_params), y_all)
    print(f"  Baseline accuracy (no protection): {baseline_acc:.2f}%")
    
    if baseline_acc < 80:
        print("\n  ⚠️  WARNING: Baseline accuracy is too low!")
        print("  Please re-train the BNN:  cd ../  && python train_bnn.py")
        sys.exit(1)
    
    os.makedirs('results', exist_ok=True)
    
    # Select security method
    method = 'row_inversion'  # Change to 'column_inversion' or 'swapping' if desired
    
    print(f"\nRunning experiments for {method.upper()} ...")
    
    # Experiment 1
    exp1_results = experiment_1_ber_impact(x_all, y_all, weights, bn_params, method)
    
    # Experiment 2
    exp2_results, exp2_remaps = experiment_2_error_correction(
        x_all, y_all, weights, bn_params, method)
    
    # Experiment 3
    exp3_keybits, exp3_tols = experiment_3_security_analysis(weights, method)
    
    # Save results
    np.savez(f'results/puf_stability_{method}.npz',
             ber_impact=exp1_results,
             error_correction=exp2_results,
             remapping=exp2_remaps,
             security_keybits=exp3_keybits,
             security_tolerances=exp3_tols)
    
    # Generate plots
    print("\nGenerating plots ...")
    plot_ber_impact({method: exp1_results}, f'results/ber_impact_{method}.png')
    plot_error_correction(exp2_results, exp2_remaps, 
                         f'results/error_correction_{method}.png')
    
    print("\n" + "="*70)
    print("  EXPERIMENT COMPLETE")
    print("  Results saved to: results/")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()