"""
XOR / Repetition-5 Fuzzy Extractor — Full BNN Integration Test
===============================================================
Runs the XOR/Rep-5 fuzzy extractor against all three security transforms
(Row Inversion, Column Inversion, Swapping) from Rajendran et al.

Usage:
  cd 03_fuzzy_extractor_xor
  python run_full_integration.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from shared.bnn_inference_engine import (
    sign_np, accuracy, numpy_bnn_forward,
    evaluate_legitimate_user, evaluate_security_method,
    load_weights_and_bn, load_test_data,
    ReRAMCrossbarBNN
)
from utils.puf_noisy import NoisyPUFKeyManager, compute_bit_error_rate
from fuzzy_extractor_xor import XORBasedFuzzyExtractor as XORFuzzyExtractor


LAYER_SHAPES = {'fc1': (512, 784), 'fc2': (512, 512), 'fc3': (10, 512)}
SECURITY_METHODS = ['row_inversion', 'column_inversion', 'swapping']
BER_LEVELS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]


def key_length(method, layer):
    out_f, in_f = LAYER_SHAPES[layer]
    if method == 'row_inversion':    return in_f
    if method == 'column_inversion': return out_f
    if method == 'swapping':         return out_f // 2
    raise ValueError(method)


def run_ber_sweep(weights, bn_params, x_all, y_all,
                  method, num_trials=5):
    """Sweep BER levels for XOR FE + one security method."""
    print(f"\n  [{method}]")
    results = {}
    for ber in BER_LEVELS:
        accs, recs = [], []
        for t in range(num_trials):
            puf = NoisyPUFKeyManager(seed=t * 997 + 42)
            fe  = XORFuzzyExtractor()
            golden_keys, recovered_keys = {}, {}

            for layer in ('fc1', 'fc2', 'fc3'):
                kl    = key_length(method, layer)
                gk    = puf.enroll(f'xor_{method}_{layer}_{t}', kl)
                noisy = puf.reconstruct(f'xor_{method}_{layer}_{t}', kl, ber)
                fe.enroll(layer, gk)
                rec, success, _ = fe.reconstruct(layer, noisy)
                golden_keys[layer]    = gk
                recovered_keys[layer] = rec if success else noisy
                recs.append(success)

            acc = evaluate_legitimate_user(x_all, y_all, weights, bn_params,
                                           method, golden_keys, recovered_keys)
            accs.append(acc)

        results[ber] = {'accuracy': float(np.mean(accs)),
                        'recovery_rate': float(np.mean(recs))}
        sym = "✓" if results[ber]['accuracy'] > 85 else "✗"
        print(f"    BER={ber:.0%}  {sym}  acc={results[ber]['accuracy']:.2f}%"
              f"  rec={results[ber]['recovery_rate']:.0%}")
    return results


def run_attacker_eval(weights, bn_params, x_all, y_all):
    """Evaluate accuracy an attacker achieves (should be ~10%)."""
    print("\n  [Attacker evaluation]")
    from utils.puf_noisy import NoisyPUFKeyManager
    for method in SECURITY_METHODS:
        puf  = NoisyPUFKeyManager(seed=99)
        keys = {l: puf.enroll(f'att_{method}_{l}', key_length(method, l))
                for l in ('fc1', 'fc2', 'fc3')}
        acc  = evaluate_security_method(x_all, y_all, weights, bn_params, method, keys)
        print(f"    {method:<22}  attacker acc = {acc:.2f}%")


def plot_results(all_results, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    colors = {'row_inversion': '#1F77B4', 'column_inversion': '#FF7F0E', 'swapping': '#2CA02C'}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy vs BER
    for method, res in all_results.items():
        bers = sorted(res.keys())
        accs = [res[b]['accuracy'] for b in bers]
        axes[0].plot([b * 100 for b in bers], accs, marker='o',
                     color=colors[method], label=method.replace('_', ' ').title(),
                     linewidth=2, markersize=7)
    axes[0].axhline(10, color='gray', linestyle='--', linewidth=1, label='Random (10%)')
    axes[0].set_xlabel('Bit Error Rate (%)'); axes[0].set_ylabel('BNN Accuracy (%)')
    axes[0].set_title('XOR/Rep-5 Fuzzy Extractor\nAccuracy vs BER', fontweight='bold')
    axes[0].legend(); axes[0].grid(alpha=0.3); axes[0].set_ylim(0, 105)

    # Recovery rate vs BER
    for method, res in all_results.items():
        bers = sorted(res.keys())
        recs = [res[b]['recovery_rate'] * 100 for b in bers]
        axes[1].plot([b * 100 for b in bers], recs, marker='s',
                     color=colors[method], label=method.replace('_', ' ').title(),
                     linewidth=2, markersize=7)
    axes[1].set_xlabel('Bit Error Rate (%)'); axes[1].set_ylabel('Key Recovery Rate (%)')
    axes[1].set_title('XOR/Rep-5 Fuzzy Extractor\nKey Recovery Rate vs BER', fontweight='bold')
    axes[1].legend(); axes[1].grid(alpha=0.3); axes[1].set_ylim(0, 105)

    plt.tight_layout()
    path = os.path.join(save_dir, 'xor_integration_results.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"\n  Saved: {path}")


def storage_report():
    """Print storage overhead for XOR/Rep-5."""
    print("\n  Storage Overhead (XOR / Rep-5):")
    print(f"  {'Layer':<8}{'Key bits':>10}{'Encoded':>12}{'Total bits':>12}")
    print(f"  {'-'*45}")
    total = 0
    for layer, (out_f, in_f) in LAYER_SHAPES.items():
        kl    = in_f  # row inversion key length
        enc   = 5 * kl
        bits  = enc * 2 + 256
        total += bits
        print(f"  {layer:<8}{kl:>10}{enc:>12}{bits:>12,}")
    print(f"  {'Total':<8}{'':>10}{'':>12}{total:>12,}")
    print(f"  Overhead: {total/sum(in_f for _,(_,in_f) in LAYER_SHAPES.items()):.1f}×")


def main():
    print("=" * 65)
    print("  XOR / Rep-5 Fuzzy Extractor — Full Integration Test")
    print("=" * 65)

    models_dir = os.path.join(os.path.dirname(__file__), '..', '01_paper_implementation', 'models')
    data_dir   = os.path.join(os.path.dirname(__file__), '..', '01_paper_implementation', 'data')

    print("\nLoading data and weights ...")
    try:
        x_all, y_all = load_test_data(data_dir)
        weights, bn_params = load_weights_and_bn(models_dir)
    except Exception as e:
        print(f"ERROR: {e}\nRun: cd 01_paper_implementation && python train_bnn.py")
        sys.exit(1)

    base_acc = accuracy(numpy_bnn_forward(x_all, weights, bn_params), y_all)
    print(f"  Baseline accuracy: {base_acc:.2f}%")

    storage_report()
    run_attacker_eval(weights, bn_params, x_all, y_all)

    all_results = {}
    for method in SECURITY_METHODS:
        all_results[method] = run_ber_sweep(weights, bn_params, x_all, y_all, method)

    plot_results(all_results, 'results')
    print("\n  Done! Plots saved to results/")


if __name__ == '__main__':
    main()
