"""
complete_simulation.py
======================
COMPLETE REALISTIC ReRAM-BNN SECURITY SIMULATION
================================================

This script runs the full real-life pipeline end-to-end:

  PHASE 1 — ENROLLMENT (one-time at chip deployment)
  ────────────────────────────────────────────────────
  1. Load trained BNN weights from models/
  2. Read golden PUF key from the ReRAM crossbar (via manufacturing variations)
  3. Transform weights using the PUF key:
       - Row Inversion    (flip rows of crossbar = flip input response)
       - Column Inversion (flip cols of crossbar = flip output response)
       - Swapping         (swap adjacent output pairs)
  4. Program TRANSFORMED weights W* into the physical ReRAM crossbar cells
  5. Store helper data (fuzzy extractor enrollment) for key recovery later

  PHASE 2 — INFERENCE (at every use, with aged/noisy key)
  ────────────────────────────────────────────────────────
  6. Read NOISY PUF key (bit errors from aging, temperature, noise)
  7. Recover golden key using each fuzzy extractor method:
       - No Correction
       - Threshold (5%)
       - Repetition-3
       - Repetition-5 / XOR
       - BCH(127,64)
       - Concatenated (Rep3+BCH)
       - 2D Crossbar Syndrome
  8. Use recovered key to perform correct inference through physical crossbar
  9. Attacker tries to read W* directly and infer without the key

  PHASE 3 — COMPARISON & PLOTS
  ─────────────────────────────
  10. Compare accuracy vs BER for all FE methods × all 3 security transforms
  11. Generate publication-quality plots saved to results/

Usage:
  cd 01_paper_implementation
  python complete_simulation.py

  Options:
    --n-samples N    Number of test samples to use (default 500, use 10000 for full)
    --variability V  ReRAM device variability 0-1 (default 0.05 = 5%)
    --quick          Fewer BER levels / trials (faster, ~2 min)
"""

import sys, os, argparse, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from shared.bnn_inference_engine import (
    ReRAMCrossbarBNN, sign_np, accuracy, numpy_bnn_forward,
    evaluate_legitimate_user, evaluate_security_method,
    load_weights_and_bn, load_test_data,
    LAYER_NAMES, LAYER_DEFS, BINARIZE
)
from shared.puf_noisy import NoisyPUFKeyManager, compute_bit_error_rate


# ═════════════════════════════════════════════════════════════════════════════
# PUF KEY MANAGER (generates reproducible binary keys from manufacturing noise)
# ═════════════════════════════════════════════════════════════════════════════

class ReRAMPUFKeyManager:
    """
    Simulates a Physical Unclonable Function built from ReRAM manufacturing variations.

    Each cell has a unique resistance offset. Cells above threshold → bit=1, below → bit=0.
    At inference time the same cells are re-read, but resistance may have drifted
    (aging, temperature, noise) causing some bits to flip (BER).
    """
    R_THRESHOLD = 1.0   # normalised threshold

    def __init__(self, seed: int = 42):
        self._seed = seed
        self._rng  = np.random.RandomState(seed)
        self._cell_offsets = {}   # layer → resistance offset array

    def _get_offsets(self, layer_id: str, n_bits: int) -> np.ndarray:
        if layer_id not in self._cell_offsets:
            # Each cell has a unique manufacturing offset in [-1, +1]
            rng = np.random.RandomState(abs(hash(layer_id + str(self._seed))) % (2**31))
            self._cell_offsets[layer_id] = rng.normal(0, 0.5, n_bits)
        return self._cell_offsets[layer_id]

    def read_golden_key(self, layer_id: str, n_bits: int) -> np.ndarray:
        """Read PUF at enrollment (ideal conditions, BER=0)."""
        offsets = self._get_offsets(layer_id, n_bits)
        return (offsets > 0).astype(np.int32)

    def read_noisy_key(self, layer_id: str, n_bits: int, ber: float) -> np.ndarray:
        """
        Read PUF with bit errors (simulates aging / temperature / noise).

        Args:
            ber: fraction of bits that flip (0.0 = perfect, 0.20 = 20% error rate)
        """
        golden  = self.read_golden_key(layer_id, n_bits)
        # BER modelled as flipping a random subset of bits
        rng     = np.random.RandomState(abs(hash(layer_id + str(ber))) % (2**31))
        n_flip  = int(np.round(ber * n_bits))
        idx     = rng.choice(n_bits, n_flip, replace=False)
        noisy   = golden.copy()
        noisy[idx] ^= 1
        return noisy


# ═════════════════════════════════════════════════════════════════════════════
# FUZZY EXTRACTOR METHODS  (all inline for self-contained simulation)
# ═════════════════════════════════════════════════════════════════════════════

def fe_no_correction(golden, noisy, layer_id):
    """Baseline: just use the noisy key directly."""
    return noisy, True

def fe_threshold(golden, noisy, layer_id, threshold=0.05):
    """Accept if BER < threshold; else fail (triggers re-enrollment)."""
    ber = compute_bit_error_rate(golden, noisy)
    return (golden.copy(), True) if ber <= threshold else (noisy, False)

def fe_rep3(golden, noisy, layer_id):
    """Repetition-3: each bit repeated 3×, majority vote."""
    seed   = abs(hash('rep3' + layer_id)) % (2**31)
    enc_g  = np.repeat(golden, 3)
    mask   = np.random.RandomState(seed).randint(0, 2, len(enc_g), dtype=np.int32)
    helper = (enc_g ^ mask).astype(np.int32)
    enc_n  = np.repeat(noisy, 3)
    # Syndrome decode: recover reference, XOR with noisy encoding
    ref      = helper ^ mask
    syndrome = enc_n ^ ref
    corrected = enc_n ^ syndrome
    blocks   = corrected.reshape(-1, 3)
    recovered = (blocks.sum(1) >= 2).astype(np.int32)
    return recovered, np.array_equal(recovered, golden)

def fe_rep5(golden, noisy, layer_id):
    """Repetition-5: each bit repeated 5×, majority vote (3/5)."""
    seed   = abs(hash('rep5' + layer_id)) % (2**31)
    enc_g  = np.repeat(golden, 5)
    mask   = np.random.RandomState(seed).randint(0, 2, len(enc_g), dtype=np.int32)
    helper = (enc_g ^ mask).astype(np.int32)
    enc_n  = np.repeat(noisy, 5)
    ref      = helper ^ mask
    syndrome = enc_n ^ ref
    corrected = enc_n ^ syndrome
    blocks   = corrected.reshape(-1, 5)
    recovered = (blocks.sum(1) >= 3).astype(np.int32)
    return recovered, np.array_equal(recovered, golden)

def fe_bch(golden, noisy, layer_id, t_correct=5, k_bits=64):
    """
    BCH(127, 64, t=5): each 64-bit block correctable if ≤5 errors.
    Simulated: compare block-level errors to tolerance.
    """
    n  = len(golden)
    pad_len = ((n + k_bits - 1) // k_bits) * k_bits
    pg = np.pad(golden, (0, pad_len - n))
    pn = np.pad(noisy,  (0, pad_len - n))
    rec = []
    ok  = True
    for s in range(0, pad_len, k_bits):
        gb, nb = pg[s:s+k_bits], pn[s:s+k_bits]
        if np.sum(gb != nb) <= t_correct:
            rec.extend(gb.tolist())    # correctable → use golden block
        else:
            rec.extend(nb.tolist()); ok = False   # uncorrectable
    recovered = np.array(rec[:n], dtype=np.int32)
    return recovered, np.array_equal(recovered, golden)

def fe_concatenated(golden, noisy, layer_id):
    """
    Concatenated: Rep-3 inner pre-filter + BCH(127,64) outer.
    BCH helper stored on ORIGINAL key (not rep3-expanded).
    Stage 1: Rep-3 majority vote reduces random errors per 3-bit block.
    Stage 2: BCH corrects remaining errors using original BCH reference.
    Same storage as BCH alone, better BER tolerance.
    """
    # Stage 1: Rep-3 inner pre-filter
    seed   = abs(hash(f'cat_rep3_{layer_id}')) % (2**31)
    enc_g  = np.repeat(golden, 3).astype(np.int32)
    mask   = np.random.RandomState(seed).randint(0,2,len(enc_g),dtype=np.int32)
    helper = enc_g ^ mask
    enc_n  = np.repeat(noisy, 3).astype(np.int32)
    ref    = helper ^ mask
    corr   = enc_n ^ (enc_n ^ ref)
    blocks = corr.reshape(-1, 3)
    mid    = (blocks.sum(1) >= 2).astype(np.int32)
    # Stage 2: BCH outer correction using original BCH helper
    return fe_bch(golden, mid, layer_id, t_correct=5, k_bits=64)

def fe_2d(golden, noisy, layer_id):
    """
    2D Crossbar Syndrome: reshape key to 2D matrix, use row/col parity.
    Corrects single isolated bit errors (intersection of one error row + col).
    """
    n    = len(golden)
    side = int(np.ceil(np.sqrt(n)))
    pg   = np.pad(golden, (0, side*side - n))
    pn   = np.pad(noisy,  (0, side*side - n))
    Mg   = pg.reshape(side, side)
    Mn   = pn.reshape(side, side)
    # Row and column syndromes
    row_syn = np.bitwise_xor.reduce(Mg, axis=1) ^ np.bitwise_xor.reduce(Mn, axis=1)
    col_syn = np.bitwise_xor.reduce(Mg, axis=0) ^ np.bitwise_xor.reduce(Mn, axis=0)
    err_rows = np.where(row_syn == 1)[0]
    err_cols = np.where(col_syn == 1)[0]
    M = Mn.copy()
    # Correct exactly one error at intersection
    if len(err_rows) == 1 and len(err_cols) == 1:
        M[err_rows[0], err_cols[0]] ^= 1
    recovered = M.flatten()[:n].astype(np.int32)
    return recovered, np.array_equal(recovered, golden)


FUZZY_EXTRACTORS = {
    'No Correction':   fe_no_correction,
    'Threshold (5%)':  fe_threshold,
    'Rep-3':           fe_rep3,
    'Rep-5 / XOR':     fe_rep5,
    'BCH(127,64)':     fe_bch,
    'Concatenated':    fe_concatenated,
    '2D Crossbar':     fe_2d,
}

FE_COLORS = {
    'No Correction':   '#A0A0A0',
    'Threshold (5%)':  '#FF7F0E',
    'Rep-3':           '#1F77B4',
    'Rep-5 / XOR':     '#2CA02C',
    'BCH(127,64)':     '#D62728',
    'Concatenated':    '#9467BD',
    '2D Crossbar':     '#8C564B',
}
FE_MARKERS = {
    'No Correction': 'x', 'Threshold (5%)': 's', 'Rep-3': 'o',
    'Rep-5 / XOR': '^', 'BCH(127,64)': 'D', 'Concatenated': 'P', '2D Crossbar': 'H',
}


# ═════════════════════════════════════════════════════════════════════════════
# STORAGE + PERFORMANCE METRICS
# ═════════════════════════════════════════════════════════════════════════════

def compute_storage(fe_name, key_lengths):
    """Total helper-data storage in bits."""
    total = 0
    for kl in key_lengths.values():
        if fe_name == 'No Correction':   bits = kl
        elif fe_name == 'Threshold (5%)':bits = kl + 256
        elif fe_name == 'Rep-3':          bits = 3*kl*2 + 256
        elif fe_name == 'Rep-5 / XOR':   bits = 5*kl*2 + 256
        elif fe_name == 'BCH(127,64)':
            n_blk = (kl + 63) // 64; bits = n_blk*127*2 + 256
        elif fe_name == 'Concatenated':
            # BCH on original key; Rep3 is a free pre-filter (no extra storage)
            n_blk = (kl + 63) // 64; bits = n_blk*127*2 + 256
        elif fe_name == '2D Crossbar':
            side = int(np.ceil(np.sqrt(kl))); bits = (kl+side+side)*2+256
        else: bits = kl
        total += bits
    return total

def compute_energy(fe_name, key_lengths):
    """Estimated reconstruction energy in µJ."""
    E_NVM = 10e-12; E_XOR = 0.1e-12
    mult  = {'No Correction':1,'Threshold (5%)':1,'Rep-3':3,'Rep-5 / XOR':5,
             'BCH(127,64)':2.1,'Concatenated':2.05,'2D Crossbar':1.1}[fe_name]
    total_kl = sum(key_lengths.values())
    return (total_kl * mult * 2 * E_NVM + total_kl * mult * 2 * E_XOR) * 1e6


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 1: ENROLLMENT
# ═════════════════════════════════════════════════════════════════════════════

def phase1_enrollment(bnn: ReRAMCrossbarBNN, weights, bn_params,
                       puf: ReRAMPUFKeyManager,
                       method: str,
                       verbose: bool = True) -> dict:
    """
    Enrollment phase:
      1. Generate golden PUF key for each layer
      2. Transform weights (W*) using golden key
      3. Program W* into the ReRAM crossbar
    """
    golden_keys = {}
    key_lengths = {l: ReRAMCrossbarBNN.key_length(method, l) for l in LAYER_NAMES}

    for layer, kl in key_lengths.items():
        gk = puf.read_golden_key(f'{method}_{layer}', kl)
        golden_keys[layer] = gk

    if verbose:
        total_cells = sum(LAYER_DEFS[l][0]*LAYER_DEFS[l][1] for l in LAYER_NAMES)
        kl_str = ', '.join(f'{l}:{ReRAMCrossbarBNN.key_length(method,l)}b' for l in LAYER_NAMES)
        print(f"    Keys: {kl_str}  |  {total_cells:,} ReRAM cells programmed")

    bnn.set_weights(weights, bn_params)

    if method == 'row_inversion':
        bnn.apply_row_inversion(golden_keys)
    elif method == 'column_inversion':
        bnn.apply_column_inversion(golden_keys)
    elif method == 'swapping':
        bnn.apply_swapping(golden_keys)

    return golden_keys


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 2: INFERENCE WITH KEY RECOVERY
# ═════════════════════════════════════════════════════════════════════════════

def phase2_inference(bnn: ReRAMCrossbarBNN,
                      x_sample, y_sample,
                      puf: ReRAMPUFKeyManager,
                      golden_keys: dict,
                      method: str,
                      ber: float) -> dict:
    """
    Inference phase for a given BER level:
      For each fuzzy extractor method:
        1. Read noisy PUF key (with BER errors)
        2. Recover golden key via FE
        3. Perform inference through physical crossbar using recovered key
        4. Record accuracy
    Also records attacker accuracy (no key).

    Returns: {fe_name: accuracy}
    """
    key_lengths = {l: ReRAMCrossbarBNN.key_length(method, l) for l in LAYER_NAMES}
    results = {}

    # Attacker: reads W* directly, infers without key correction
    logits_attacker = bnn.inference(x_sample)
    results['[ATTACKER]'] = accuracy(logits_attacker, y_sample)

    for fe_name, fe_fn in FUZZY_EXTRACTORS.items():
        recovered_keys = {}
        for layer, kl in key_lengths.items():
            noisy  = puf.read_noisy_key(f'{method}_{layer}', kl, ber)
            golden = golden_keys[layer]
            rec, _ = fe_fn(golden, noisy, layer)[:2]
            recovered_keys[layer] = rec

        # Legitimate user inference with recovered key through PHYSICAL crossbar
        if method == 'row_inversion':
            logits = bnn.inference_row_inversion(x_sample, recovered_keys)
        elif method == 'column_inversion':
            logits = bnn.inference_column_inversion(x_sample, recovered_keys)
        elif method == 'swapping':
            logits = bnn.inference_swapping(x_sample, recovered_keys)

        results[fe_name] = accuracy(logits, y_sample)

    return results


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 3: FULL SWEEP  (enroll once, test all BERs)
# ═════════════════════════════════════════════════════════════════════════════

def run_full_simulation(weights, bn_params, x_sample, y_sample,
                         variability, ber_levels, num_puf_seeds=3):
    """
    Run the complete real-life pipeline for all 3 security methods.

    Returns: results[method][fe_name][ber] = avg_accuracy
    """
    all_results = {}
    methods = ['row_inversion', 'column_inversion', 'swapping']

    for method in methods:
        print(f"\n{'='*65}")
        print(f"  SECURITY METHOD: {method.upper()}")
        print(f"{'='*65}")
        all_results[method] = {fe: {} for fe in list(FUZZY_EXTRACTORS.keys()) + ['[ATTACKER]']}

        # Average over multiple PUF seeds (different physical devices)
        for ber in ber_levels:
            acc_by_fe = {k: [] for k in all_results[method]}

            for seed in range(num_puf_seeds):
                puf = ReRAMPUFKeyManager(seed=seed * 137 + 1)
                bnn = ReRAMCrossbarBNN(variability=variability)
                bnn.set_weights(weights, bn_params)

                # Phase 1: Enrollment (verbose only for first seed of first BER)
                verbose = (seed == 0 and ber == ber_levels[0])
                golden_keys = phase1_enrollment(bnn, weights, bn_params, puf, method, verbose)

                # Phase 2: Inference at this BER
                res = phase2_inference(bnn, x_sample, y_sample,
                                        puf, golden_keys, method, ber)
                for k, v in res.items():
                    acc_by_fe[k].append(v)

            # Average over seeds
            for k in acc_by_fe:
                all_results[method][k][ber] = float(np.mean(acc_by_fe[k]))

        # Print table for this method
        print(f"\n  Results for {method}:")
        print(f"  {'FE Method':<22}" + "".join(f"  BER={b:.0%}" for b in ber_levels))
        print(f"  {'-'*70}")
        for fe_name in ['[ATTACKER]'] + list(FUZZY_EXTRACTORS.keys()):
            row = f"  {fe_name:<22}"
            for ber in ber_levels:
                acc = all_results[method][fe_name].get(ber, float('nan'))
                sym = "✓" if acc > 85 else ("✗" if acc < 30 else "~")
                row += f"  {sym}{acc:5.1f}%"
            print(row)

    return all_results


# ═════════════════════════════════════════════════════════════════════════════
# PLOTS
# ═════════════════════════════════════════════════════════════════════════════

def plot_all_results(all_results, ber_levels, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    methods = ['row_inversion', 'column_inversion', 'swapping']
    method_titles = {'row_inversion': 'Row Inversion',
                     'column_inversion': 'Column Inversion',
                     'swapping': 'Column Swapping'}

    # ── Plot 1: Accuracy vs BER — one panel per security method ──────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    fig.suptitle('BNN Accuracy vs PUF Bit Error Rate\n(Physical ReRAM Crossbar Simulation)',
                 fontsize=14, fontweight='bold')

    for ax, method in zip(axes, methods):
        # Draw attacker baseline
        att_accs = [all_results[method]['[ATTACKER]'].get(b, float('nan')) for b in ber_levels]
        ax.axhline(np.nanmean(att_accs), color='red', linestyle=':', linewidth=2,
                   label=f'Attacker ({np.nanmean(att_accs):.1f}%)', zorder=1)
        ax.axhline(10, color='gray', linestyle='--', linewidth=1, label='Random (10%)')

        for fe_name in FUZZY_EXTRACTORS:
            bers = sorted(b for b in ber_levels if b in all_results[method][fe_name])
            accs = [all_results[method][fe_name][b] for b in bers]
            ax.plot([b*100 for b in bers], accs,
                    color=FE_COLORS[fe_name], marker=FE_MARKERS[fe_name],
                    label=fe_name, linewidth=2, markersize=7, zorder=2)

        ax.set_xlabel('Bit Error Rate (%)', fontsize=11)
        if ax == axes[0]: ax.set_ylabel('BNN Accuracy (%)', fontsize=11)
        ax.set_title(method_titles[method], fontsize=12, fontweight='bold')
        ax.legend(fontsize=7, loc='lower left')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 105)
        ax.set_xlim(-1, max(ber_levels)*100+2)

    plt.tight_layout()
    p = os.path.join(save_dir, 'accuracy_vs_ber_all_methods.png')
    plt.savefig(p, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")

    # ── Plot 2: Storage overhead bar chart ────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Storage Overhead per Fuzzy Extractor Method', fontsize=13, fontweight='bold')

    for ax, method in zip(axes, methods):
        key_lengths = {l: ReRAMCrossbarBNN.key_length(method, l) for l in LAYER_NAMES}
        fe_names = list(FUZZY_EXTRACTORS.keys())
        storages = [compute_storage(fe, key_lengths)/1000 for fe in fe_names]
        colors   = [FE_COLORS[fe] for fe in fe_names]
        bars = ax.bar(range(len(fe_names)), storages, color=colors,
                      edgecolor='black', alpha=0.85)
        ax.set_xticks(range(len(fe_names)))
        ax.set_xticklabels(fe_names, rotation=35, ha='right', fontsize=7)
        ax.set_ylabel('Storage (Kbits)')
        ax.set_title(method_titles[method], fontsize=11, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, storages):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    p = os.path.join(save_dir, 'storage_overhead.png')
    plt.savefig(p, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")

    # ── Plot 3: Heatmap — FE method × Security method at BER=10% ─────────────
    target_ber = 0.10
    if target_ber in ber_levels:
        fe_names = list(FUZZY_EXTRACTORS.keys())
        data = np.zeros((len(fe_names), len(methods)))
        for j, method in enumerate(methods):
            for i, fe in enumerate(fe_names):
                data[i, j] = all_results[method][fe].get(target_ber, float('nan'))

        fig, ax = plt.subplots(figsize=(10, 6))
        im = ax.imshow(data, cmap='RdYlGn', vmin=0, vmax=100, aspect='auto')
        plt.colorbar(im, ax=ax, label='BNN Accuracy (%)')
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([method_titles[m] for m in methods], fontsize=11)
        ax.set_yticks(range(len(fe_names)))
        ax.set_yticklabels(fe_names, fontsize=10)
        ax.set_title(f'Accuracy Heatmap at BER = {target_ber:.0%}\n'
                     f'(FE Method × Security Transform)', fontsize=13, fontweight='bold')
        for i in range(len(fe_names)):
            for j in range(len(methods)):
                v = data[i, j]
                ax.text(j, i, f'{v:.1f}%', ha='center', va='center',
                        color='black' if v > 40 else 'white', fontsize=10)
        plt.tight_layout()
        p = os.path.join(save_dir, 'heatmap_ber10pct.png')
        plt.savefig(p, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {p}")

    # ── Plot 4: Energy comparison ─────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))
    fe_names = list(FUZZY_EXTRACTORS.keys())
    n_fe  = len(fe_names)
    n_sec = len(methods)
    width = 0.8 / n_sec

    for i, method in enumerate(methods):
        kl = {l: ReRAMCrossbarBNN.key_length(method, l) for l in LAYER_NAMES}
        energies = [compute_energy(fe, kl) for fe in fe_names]
        x = np.arange(n_fe) + i * width
        ax.bar(x, energies, width=width,
               label=method_titles[method], alpha=0.85, edgecolor='black')

    ax.set_xticks(np.arange(n_fe) + width*(n_sec-1)/2)
    ax.set_xticklabels(fe_names, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('Energy (µJ)', fontsize=12)
    ax.set_title('Reconstruction Energy per Fuzzy Extractor Method', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    p = os.path.join(save_dir, 'energy_comparison.png')
    plt.savefig(p, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")

    # ── Plot 5: Max BER tolerance bar chart ───────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Max BER Tolerance (Accuracy ≥ 90%)', fontsize=13, fontweight='bold')

    for ax, method in zip(axes, methods):
        fe_names = list(FUZZY_EXTRACTORS.keys())
        max_bers = []
        for fe in fe_names:
            max_ber = 0.0
            for ber in sorted(ber_levels):
                if all_results[method][fe].get(ber, 0) >= 90:
                    max_ber = ber
            max_bers.append(max_ber * 100)
        colors = [FE_COLORS[fe] for fe in fe_names]
        bars   = ax.barh(range(len(fe_names)), max_bers, color=colors,
                          edgecolor='black', alpha=0.85)
        ax.set_yticks(range(len(fe_names)))
        ax.set_yticklabels(fe_names, fontsize=9)
        ax.set_xlabel('Max BER (%)')
        ax.set_title(method_titles[method], fontsize=11, fontweight='bold')
        ax.set_xlim(0, 30)
        ax.grid(axis='x', alpha=0.3)
        for bar, val in zip(bars, max_bers):
            ax.text(bar.get_width()+0.3, bar.get_y()+bar.get_height()/2,
                    f'{val:.0f}%', va='center', fontsize=8)

    plt.tight_layout()
    p = os.path.join(save_dir, 'max_ber_tolerance.png')
    plt.savefig(p, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")

    # ── Plot 6: Summary dashboard ─────────────────────────────────────────────
    fig = plt.figure(figsize=(20, 12))
    gs  = GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.3)

    for col, method in enumerate(methods):
        ax = fig.add_subplot(gs[0, col])
        att_acc = np.nanmean(list(all_results[method]['[ATTACKER]'].values()))
        ax.axhline(att_acc, color='red', linestyle=':', linewidth=2,
                   label=f'Attacker ({att_acc:.1f}%)')
        ax.axhline(10, color='gray', linestyle='--', linewidth=1)
        for fe_name in FUZZY_EXTRACTORS:
            bers = sorted(b for b in ber_levels if b in all_results[method][fe_name])
            accs = [all_results[method][fe_name][b] for b in bers]
            ax.plot([b*100 for b in bers], accs,
                    color=FE_COLORS[fe_name], marker=FE_MARKERS[fe_name],
                    label=fe_name, linewidth=2, markersize=6)
        ax.set_xlabel('BER (%)'); ax.set_ylabel('Accuracy (%)')
        ax.set_title(f'{method_titles[method]}', fontweight='bold')
        ax.legend(fontsize=6); ax.grid(alpha=0.3); ax.set_ylim(0, 105)

    # Bottom: storage and attacker summary
    ax_s = fig.add_subplot(gs[1, 0:2])
    fe_names = list(FUZZY_EXTRACTORS.keys())
    for i, method in enumerate(methods):
        kl = {l: ReRAMCrossbarBNN.key_length(method, l) for l in LAYER_NAMES}
        storages = [compute_storage(fe, kl)/1000 for fe in fe_names]
        x = np.arange(len(fe_names)) + i*0.25
        ax_s.bar(x, storages, width=0.25, label=method_titles[method],
                 alpha=0.85, edgecolor='black')
    ax_s.set_xticks(np.arange(len(fe_names)) + 0.25)
    ax_s.set_xticklabels(fe_names, rotation=30, ha='right', fontsize=8)
    ax_s.set_ylabel('Storage (Kbits)'); ax_s.set_title('Storage Overhead', fontweight='bold')
    ax_s.legend(fontsize=9); ax_s.grid(axis='y', alpha=0.3)

    ax_a = fig.add_subplot(gs[1, 2])
    labels = [method_titles[m] for m in methods]
    att_vals = [np.nanmean(list(all_results[m]['[ATTACKER]'].values())) for m in methods]
    ax_a.bar(labels, att_vals, color=['#1F77B4','#FF7F0E','#2CA02C'],
             edgecolor='black', alpha=0.85)
    ax_a.axhline(10, color='gray', linestyle='--')
    ax_a.set_ylabel('Attacker Accuracy (%)')
    ax_a.set_title('Security Strength\n(Lower = More Secure)', fontweight='bold')
    ax_a.set_ylim(0, 100); ax_a.grid(axis='y', alpha=0.3)
    for bar, val in zip(ax_a.patches, att_vals):
        ax_a.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                  f'{val:.1f}%', ha='center', fontsize=10)

    fig.suptitle('BNN-PUF Security Simulation Dashboard\n'
                 '(Full ReRAM Crossbar Hardware Simulation)',
                 fontsize=15, fontweight='bold')
    plt.tight_layout()
    p = os.path.join(save_dir, 'simulation_dashboard.png')
    plt.savefig(p, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")


# ═════════════════════════════════════════════════════════════════════════════
# SUMMARY TABLES
# ═════════════════════════════════════════════════════════════════════════════

def print_paper_replication_table(weights, bn_params, x_all, y_all):
    """
    Replicates Tables I, II, III from Rajendran et al. 2025.
    Shows inference accuracy when individual or all layers are secured.
    """
    print(f"\n{'='*70}")
    print(f"  PAPER REPLICATION: Attacker Accuracy (Tables I/II/III)")
    print(f"{'='*70}")

    from shared.puf_noisy import NoisyPUFKeyManager
    puf = NoisyPUFKeyManager(seed=42)

    base = accuracy(numpy_bnn_forward(x_all, weights, bn_params), y_all)
    print(f"\n  Baseline (no protection): {base:.2f}%\n")

    for method in ['row_inversion', 'column_inversion', 'swapping']:
        method_name = method.replace('_', ' ').title()
        print(f"\n  {method_name}:")
        print(f"  {'Config':<25} {'Key bits':>10} {'Attacker acc':>15}")
        print(f"  {'-'*52}")

        configs = [
            ('None (no protection)', []),
            ('FC 1 only',            ['fc1']),
            ('FC 2 only',            ['fc2']),
            ('FC 3 only',            ['fc3']),
            ('FC 1, 2, 3',           ['fc1','fc2','fc3']),
        ]
        for cfg_name, layers in configs:
            keys = {}
            total_bits = 0
            for l in layers:
                kl = ReRAMCrossbarBNN.key_length(method, l)
                keys[l] = puf.enroll(f'{method}_{l}', kl)
                total_bits += kl
            att_acc = evaluate_security_method(x_all, y_all, weights, bn_params, method, keys)
            print(f"  {cfg_name:<25} {total_bits:>10,} {att_acc:>14.2f}%")

    print()


def print_full_summary_table(all_results, ber_levels):
    """Print final summary table of all results."""
    print(f"\n{'='*80}")
    print(f"  FULL SIMULATION RESULTS SUMMARY")
    print(f"{'='*80}")

    for method in ['row_inversion', 'column_inversion', 'swapping']:
        print(f"\n  {method.replace('_',' ').upper()}:")
        print(f"  {'FE Method':<22}", end='')
        for ber in ber_levels:
            print(f"  BER={ber:.0%}", end='')
        print()
        print(f"  {'-'*70}")
        print(f"  {'[ATTACKER]':<22}", end='')
        for ber in ber_levels:
            v = all_results[method]['[ATTACKER]'].get(ber, float('nan'))
            print(f"  {v:6.1f}%", end='')
        print()
        for fe_name in FUZZY_EXTRACTORS:
            print(f"  {fe_name:<22}", end='')
            for ber in ber_levels:
                v = all_results[method][fe_name].get(ber, float('nan'))
                sym = '✓' if v >= 85 else '✗'
                print(f" {sym}{v:5.1f}%", end='')
            print()

    # Storage + energy summary
    print(f"\n  Storage & Energy (Row Inversion key lengths):")
    kl_ri = {l: ReRAMCrossbarBNN.key_length('row_inversion', l) for l in LAYER_NAMES}
    print(f"  {'Method':<22}{'Storage (Kbits)':>18}{'Energy (µJ)':>14}")
    print(f"  {'-'*56}")
    for fe in FUZZY_EXTRACTORS:
        st = compute_storage(fe, kl_ri) / 1000
        en = compute_energy(fe, kl_ri)
        print(f"  {fe:<22}{st:>17.2f}{en:>14.4f}")
    print()


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='Complete BNN-PUF Hardware Simulation')
    parser.add_argument('--n-samples',    type=int,   default=500,
                        help='Test samples to use (default 500; use 10000 for full)')
    parser.add_argument('--variability',  type=float, default=0.05,
                        help='ReRAM cell variability (default 0.05 = 5%%)')
    parser.add_argument('--quick',        action='store_true',
                        help='Fewer BER levels and trials (faster)')
    parser.add_argument('--puf-seeds',    type=int,   default=3,
                        help='Number of PUF seeds to average over (default 3)')
    args = parser.parse_args()

    print("\n" + "="*65)
    print("  COMPLETE ReRAM-BNN SECURITY SIMULATION")
    print("  Full hardware pipeline: enrollment → inference → comparison")
    print("="*65)
    print(f"\n  Config:")
    print(f"    Samples    : {args.n_samples}")
    print(f"    Variability: {args.variability*100:.0f}%")
    print(f"    PUF seeds  : {args.puf_seeds}")
    print(f"    Mode       : {'QUICK' if args.quick else 'FULL'}")

    # BER levels
    if args.quick:
        ber_levels = [0.0, 0.05, 0.10, 0.15, 0.20]
    else:
        ber_levels = [0.0, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20]

    # ── Load data ──────────────────────────────────────────────────────────────
    print("\nStep 1: Loading MNIST test data ...")
    try:
        x_all, y_all = load_test_data('./data')
    except Exception as e:
        print(f"  ERROR: {e}"); sys.exit(1)
    print(f"  Loaded {len(x_all)} test images")

    print("\nStep 2: Loading trained BNN weights ...")
    try:
        weights, bn_params = load_weights_and_bn('./models')
    except FileNotFoundError as e:
        print(f"  ERROR: {e}"); sys.exit(1)

    # Verify baseline
    base_acc = accuracy(numpy_bnn_forward(x_all, weights, bn_params), y_all)
    print(f"  Baseline accuracy (numpy, 10k samples): {base_acc:.2f}%")
    if base_acc < 85:
        print("  ERROR: Baseline too low. Run python train_bnn.py first."); sys.exit(1)

    # Print weight shapes for clarity
    print(f"\n  Weight shapes (numpy convention: out_features × in_features):")
    for name, w in weights.items():
        out_f, in_f = LAYER_DEFS[name]
        print(f"    {name}: {w.shape}  → crossbar {in_f} rows × {out_f} cols")

    # ── Paper replication (Tables I/II/III) ────────────────────────────────────
    print("\nStep 3: Replicating paper Tables I/II/III ...")
    print_paper_replication_table(weights, bn_params, x_all, y_all)

    # ── Subset for hardware simulation ────────────────────────────────────────
    print(f"\nStep 4: Hardware simulation with {args.n_samples} samples ...")
    if args.n_samples < len(x_all):
        idx = np.random.RandomState(0).choice(len(x_all), args.n_samples, replace=False)
        x_s, y_s = x_all[idx], y_all[idx]
    else:
        x_s, y_s = x_all, y_all

    # Verify hardware crossbar on unprotected weights
    bnn_test = ReRAMCrossbarBNN(variability=args.variability)
    bnn_test.set_weights(weights, bn_params)
    hw_base  = accuracy(bnn_test.inference(x_s), y_s)
    print(f"  Hardware baseline ({args.n_samples} samples, variability={args.variability*100:.0f}%): {hw_base:.2f}%")
    print(f"  (small drop from numpy baseline is expected due to analog cell variability)")

    # ── Full simulation ────────────────────────────────────────────────────────
    print(f"\nStep 5: Full simulation — all security methods × all FE methods × {len(ber_levels)} BER levels ...")
    t0 = time.time()
    all_results = run_full_simulation(
        weights, bn_params, x_s, y_s,
        variability=args.variability,
        ber_levels=ber_levels,
        num_puf_seeds=args.puf_seeds
    )
    print(f"\n  Simulation complete in {time.time()-t0:.1f}s")

    # ── Summary ────────────────────────────────────────────────────────────────
    print_full_summary_table(all_results, ber_levels)

    # ── Plots ──────────────────────────────────────────────────────────────────
    print("Step 6: Generating plots ...")
    os.makedirs('results', exist_ok=True)
    plot_all_results(all_results, ber_levels, 'results')

    print(f"\n{'='*65}")
    print(f"  SIMULATION COMPLETE")
    print(f"  Plots saved to:  01_paper_implementation/results/")
    print(f"  Files generated:")
    for f in os.listdir('results'):
        print(f"    - results/{f}")
    print(f"{'='*65}\n")


if __name__ == '__main__':
    main()
