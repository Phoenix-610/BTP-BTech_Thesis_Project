"""
ReRAM BNN Visualization Suite
===============================
Creates comprehensive visualizations of:
  1. ReRAM crossbar architecture (physical structure)
  2. BNN layer crossbars with trained weights
  3. Row/Column Inversion & Swapping transformations side-by-side
  4. PUF key generation from manufacturing variations
  5. Fuzzy extractor pipeline (enrollment → drift → recovery)
  6. Full security pipeline diagram
  7. Conductance distribution (LRS vs HRS)

Usage:
  cd 01_paper_implementation
  python visualize_reram.py

  All plots saved to results/visualizations/
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patheffects as pe

from shared.bnn_inference_engine import (
    ReRAMCrossbar, ReRAMCrossbarBNN, sign_np, accuracy, numpy_bnn_forward,
    load_weights_and_bn, load_test_data, LAYER_NAMES, LAYER_DEFS
)
from shared.puf_noisy import NoisyPUFKeyManager, compute_bit_error_rate

SAVE_DIR = 'results/visualizations'
os.makedirs(SAVE_DIR, exist_ok=True)

# ── Colour palette ─────────────────────────────────────────────────────────────
C_LRS    = '#D62728'   # red  = LRS (+1 weight)
C_HRS    = '#1F77B4'   # blue = HRS (-1 weight)
C_PUF    = '#9467BD'   # purple = PUF
C_KEY    = '#2CA02C'   # green = key
C_ATTACK = '#FF7F0E'   # orange = attacker
C_LEGIT  = '#2CA02C'   # green = legitimate user
C_ARROW  = '#333333'


# ═══════════════════════════════════════════════════════════════════════════════
# 1. RERAM CROSSBAR ARCHITECTURE
# ═══════════════════════════════════════════════════════════════════════════════

def plot_reram_crossbar_architecture():
    """Physical crossbar structure with word/bit lines and memristive cells."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('ReRAM Crossbar Architecture', fontsize=16, fontweight='bold')

    # ── Left: physical crossbar grid ─────────────────────────────────────────
    ax = axes[0]
    N = 6   # small demo grid
    ax.set_xlim(-0.5, N + 0.5)
    ax.set_ylim(-0.5, N + 0.5)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Differential-Pair Crossbar\n(Each weight = 2 cells)', fontsize=12)

    # Draw word lines (horizontal)
    for r in range(N):
        ax.axhline(r, 0.05, 0.95, color='#888', lw=1.5, zorder=1)
        ax.text(-0.35, r, f'WL{r}', ha='right', va='center', fontsize=8, color='#444')

    # Draw bit lines (vertical)
    for c in range(N):
        ax.axvline(c, 0.05, 0.95, color='#888', lw=1.5, zorder=1)
        ax.text(c, N - 0.2, f'BL{c}', ha='center', va='bottom', fontsize=8, color='#444')

    # Simulate small weight matrix
    np.random.seed(7)
    W = np.sign(np.random.randn(N, N)); W[W == 0] = 1

    # Draw cells
    for r in range(N):
        for c in range(N):
            w = W[r, c]
            color = C_LRS if w == 1 else C_HRS
            # Top cell (pos)
            circ_top = Circle((c, r + 0.15), 0.12, color=color, zorder=3,
                              linewidth=0.8, edgecolor='white')
            # Bottom cell (neg, opposite)
            color_bot = C_HRS if w == 1 else C_LRS
            circ_bot  = Circle((c, r - 0.15), 0.12, color=color_bot, zorder=3,
                               linewidth=0.8, edgecolor='white')
            ax.add_patch(circ_top)
            ax.add_patch(circ_bot)

    # Legend
    lrs_p = mpatches.Patch(color=C_LRS, label='LRS (~1 kΩ)  = +1')
    hrs_p = mpatches.Patch(color=C_HRS, label='HRS (~100 kΩ) = −1')
    ax.legend(handles=[lrs_p, hrs_p], loc='lower right', fontsize=9)

    # Labels
    ax.text(N / 2, -0.4, 'Output Neurons (Bit Lines)', ha='center',
            fontsize=10, style='italic')
    ax.text(-0.5, N / 2, 'Input Features\n(Word Lines)', ha='center',
            va='center', fontsize=10, style='italic', rotation=90)

    # ── Right: cell detail (differential pair) ────────────────────────────────
    ax2 = axes[1]
    ax2.set_xlim(0, 10); ax2.set_ylim(0, 12)
    ax2.axis('off')
    ax2.set_title('Differential-Pair Cell\n(Weight = +1 example)', fontsize=12)

    def draw_box(ax, x, y, w, h, color, label, fontsize=9):
        rect = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.1',
                              facecolor=color, edgecolor='black', linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha='center', va='center',
                fontsize=fontsize, fontweight='bold', color='white')

    # Word line
    ax2.axhline(9, 0.05, 0.95, color='#555', lw=3)
    ax2.text(0.3, 9.2, 'Word Line\n(V_READ = 0.2V)', fontsize=9, color='#555')

    # Positive cell (LRS)
    draw_box(ax2, 3.5, 6.5, 1.5, 1.8, C_LRS, 'LRS\n1kΩ', 10)
    ax2.annotate('', xy=(4.25, 6.5), xytext=(4.25, 9),
                 arrowprops=dict(arrowstyle='->', color='black', lw=1.5))
    ax2.text(5.0, 7.5, 'G_pos = 1/R_LRS', fontsize=8.5)

    # Negative cell (HRS)
    draw_box(ax2, 3.5, 3.0, 1.5, 1.8, C_HRS, 'HRS\n100kΩ', 10)
    ax2.annotate('', xy=(4.25, 4.8), xytext=(4.25, 6.5),
                 arrowprops=dict(arrowstyle='->', color='black', lw=1.5))
    ax2.text(5.0, 4.2, 'G_neg = 1/R_HRS', fontsize=8.5)

    # Bit line
    ax2.axhline(2.5, 0.35, 0.65, color='#555', lw=3)
    ax2.text(0.3, 2.0, 'Bit Line\n(Output current)', fontsize=9, color='#555')

    # Differential output
    ax2.annotate('', xy=(4.25, 2.5), xytext=(4.25, 3.0),
                 arrowprops=dict(arrowstyle='->', color='black', lw=1.5))

    # Output formula
    draw_box(ax2, 2.5, 0.2, 3.5, 1.8, '#2CA02C',
             'I = (G_pos - G_neg)·V\n  ∝ +1  (W=+1)', 8.5)

    # Conductance values
    ax2.text(0.3, 10.8,
             'G_LRS ≈ 1 mS  (R=1kΩ)\n'
             'G_HRS ≈ 10 µS (R=100kΩ)\n'
             'G_diff = G_LRS - G_HRS ≈ G_LRS\n'
             'I_out = V_READ × G_diff ∝ weight',
             fontsize=8.5, family='monospace',
             bbox=dict(boxstyle='round', fc='#f5f5f5', ec='#bbb'))

    plt.tight_layout()
    path = f'{SAVE_DIR}/01_reram_crossbar_architecture.png'
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


# ═══════════════════════════════════════════════════════════════════════════════
# 2. CONDUCTANCE DISTRIBUTION (LRS vs HRS with variability)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_conductance_distribution():
    """Show LRS/HRS conductance distributions and read margin."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('ReRAM Device Statistics: LRS vs HRS Distributions',
                 fontsize=14, fontweight='bold')

    for ax, variability, title in zip(
            axes,
            [0.05, 0.20],
            ['5% Variability (Good device)', '20% Variability (Aged device)']):

        rng = np.random.RandomState(42)
        n   = 5000

        R_LRS = 1e3 * np.exp(rng.normal(0, 0.05 * variability / 0.05, n))
        R_HRS = 1e5 * np.exp(rng.normal(0, 0.08 * variability / 0.05, n))
        G_LRS = 1e3 / R_LRS   # in mS
        G_HRS = 1e3 / R_HRS

        bins = np.linspace(0, 2.5, 80)
        ax.hist(G_LRS, bins=bins, color=C_LRS, alpha=0.7, density=True,
                label=f'LRS (μ={np.mean(G_LRS):.2f} mS)', edgecolor='white')
        ax.hist(G_HRS, bins=np.linspace(0, 0.025, 80) * 100,
                color=C_HRS, alpha=0.7, density=True,
                label=f'HRS (μ={np.mean(G_HRS)*1000:.2f} µS→ scaled)', edgecolor='white')

        ax.axvline(0.5, color='green', linestyle='--', lw=2, label='Read threshold')
        # Overlap region
        overlap = np.mean(G_HRS > 0.5)
        ax.set_xlabel('Conductance (mS)', fontsize=11)
        ax.set_ylabel('Probability Density', fontsize=11)
        ax.set_title(f'{title}\nError Rate ≈ {overlap*100:.2f}%', fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    path = f'{SAVE_DIR}/02_conductance_distribution.png'
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


# ═══════════════════════════════════════════════════════════════════════════════
# 3. BNN LAYER CROSSBARS (trained weights heatmap)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_weight_crossbars(weights):
    """Show trained weight matrices as crossbar heatmaps."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Trained BNN Weight Matrices (ReRAM Crossbar Mapping)',
                 fontsize=14, fontweight='bold')

    cmap = LinearSegmentedColormap.from_list('bnn', [C_HRS, '#ffffff', C_LRS])

    for ax, name in zip(axes, LAYER_NAMES):
        W = weights[name]       # (out, in)
        out_f, in_f = W.shape

        # Show a representative subsection
        sub_r = min(64, out_f)
        sub_c = min(64, in_f)
        W_sub = W[:sub_r, :sub_c]

        im = ax.imshow(W_sub, cmap=cmap, vmin=-1, vmax=1,
                       aspect='auto', interpolation='none')

        n_lrs = int((W_sub == 1).sum())
        n_hrs = int((W_sub == -1).sum())
        ax.set_title(
            f'Layer {name.upper()} ({out_f}×{in_f} = {out_f*in_f:,} weights)\n'
            f'Showing {sub_r}×{sub_c} subset  |  '
            f'+1: {n_lrs/W_sub.size*100:.1f}%  −1: {n_hrs/W_sub.size*100:.1f}%',
            fontsize=10)
        ax.set_xlabel(f'Input features ({in_f})', fontsize=9)
        ax.set_ylabel(f'Output neurons ({out_f})', fontsize=9)
        plt.colorbar(im, ax=ax, shrink=0.8,
                     ticks=[-1, 0, 1], label='Weight (−1/+1)')

    plt.tight_layout()
    path = f'{SAVE_DIR}/03_weight_crossbars.png'
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


# ═══════════════════════════════════════════════════════════════════════════════
# 4. SECURITY TRANSFORMATIONS SIDE-BY-SIDE
# ═══════════════════════════════════════════════════════════════════════════════

def plot_security_transformations(weights):
    """Show W → W* for all three security methods on FC1 subset."""
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    fig.suptitle('PUF-Based Weight Transformations: Original W vs Protected W*',
                 fontsize=14, fontweight='bold')

    cmap = LinearSegmentedColormap.from_list('bnn', [C_HRS, '#f5f5f5', C_LRS])
    np.random.seed(42)
    puf  = NoisyPUFKeyManager(seed=42)
    W    = weights['fc1'][:32, :32]    # 32×32 subset
    out_f, in_f = W.shape

    def show(ax, mat, title, xlabel='', ylabel=''):
        ax.imshow(mat, cmap=cmap, vmin=-1, vmax=1,
                  aspect='auto', interpolation='none')
        ax.set_title(title, fontsize=9, pad=4)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(labelsize=7)

    # Original
    show(axes[0, 0], W, 'Original W\n(unprotected)', 'Input features', 'Output neurons')
    show(axes[1, 0], W, 'Original W\n(reference)',   'Input features', 'Output neurons')

    # ── Row Inversion ────────────────────────────────────────────────────────
    key_ri = puf.enroll('vis_ri', in_f)
    W_ri   = W.copy(); W_ri[:, key_ri == 1] *= -1

    show(axes[0, 1], W_ri,
         f'Row Inversion W*\n(key: {key_ri.sum()} / {in_f} bits flipped)',
         'Input features', '')

    # Difference map
    diff = W_ri - W
    axes[1, 1].imshow(diff, cmap='RdGy', vmin=-2, vmax=2,
                       aspect='auto', interpolation='none')
    axes[1, 1].set_title('Difference (red=flipped)', fontsize=9, pad=4)
    axes[1, 1].set_xlabel('Input features', fontsize=8)

    # ── Column Inversion ──────────────────────────────────────────────────────
    key_ci = puf.enroll('vis_ci', out_f)
    W_ci   = W.copy(); W_ci[key_ci == 1, :] *= -1

    show(axes[0, 2], W_ci,
         f'Column Inversion W*\n(key: {key_ci.sum()} / {out_f} bits flipped)',
         'Input features', '')

    diff2 = W_ci - W
    axes[1, 2].imshow(diff2, cmap='RdGy', vmin=-2, vmax=2,
                       aspect='auto', interpolation='none')
    axes[1, 2].set_title('Difference (red=flipped)', fontsize=9, pad=4)
    axes[1, 2].set_xlabel('Input features', fontsize=8)

    # ── Swapping ──────────────────────────────────────────────────────────────
    key_sw = puf.enroll('vis_sw', out_f // 2)
    W_sw   = W.copy()
    for i in range(0, out_f - 1, 2):
        ki = i // 2
        if ki < len(key_sw) and key_sw[ki] == 1:
            W_sw[[i, i+1], :] = W_sw[[i+1, i], :]

    show(axes[0, 3], W_sw,
         f'Swapping W*\n(key: {key_sw.sum()} / {out_f//2} pairs swapped)',
         'Input features', '')

    diff3 = W_sw - W
    axes[1, 3].imshow(diff3, cmap='RdGy', vmin=-2, vmax=2,
                       aspect='auto', interpolation='none')
    axes[1, 3].set_title('Difference (red=swapped)', fontsize=9, pad=4)
    axes[1, 3].set_xlabel('Input features', fontsize=8)

    plt.tight_layout()
    path = f'{SAVE_DIR}/04_security_transformations.png'
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


# ═══════════════════════════════════════════════════════════════════════════════
# 5. PUF KEY GENERATION FROM MANUFACTURING VARIABILITY
# ═══════════════════════════════════════════════════════════════════════════════

def plot_puf_generation():
    """Visualize PUF key generation from ReRAM resistance variations."""
    fig = plt.figure(figsize=(16, 9))
    gs  = GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)
    fig.suptitle('PUF Key Generation from ReRAM Manufacturing Variations',
                 fontsize=14, fontweight='bold')

    # ── Top-left: resistance distribution of PUF cells ────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    rng = np.random.RandomState(42)
    n_cells = 100
    # PUF cells have broad distribution centred at threshold
    resistances = rng.normal(1.0, 0.3, n_cells)   # normalised around threshold=1.0

    colors_cell = [C_LRS if r > 1.0 else C_HRS for r in resistances]
    x_pos       = np.arange(n_cells)
    ax1.bar(x_pos, resistances, color=colors_cell, width=0.8, alpha=0.85)
    ax1.axhline(1.0, color='black', linestyle='--', lw=2, label='Threshold R_thr')
    ax1.set_xlabel('Cell Index', fontsize=9)
    ax1.set_ylabel('Normalised Resistance', fontsize=9)
    ax1.set_title('PUF Cell Resistance\n(Manufacturing Variation)', fontsize=10)
    ax1.legend(fontsize=8)
    ax1.grid(axis='y', alpha=0.3)

    # ── Top-middle: resulting binary key ──────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    key  = (resistances > 1.0).astype(int)
    key2D = key.reshape(10, 10)
    ax2.imshow(key2D, cmap=LinearSegmentedColormap.from_list('key', [C_HRS, C_LRS]),
               vmin=0, vmax=1, aspect='auto', interpolation='none')
    ax2.set_title(f'Golden PUF Key\n({key.sum()} ones, {(~key.astype(bool)).sum()} zeros)',
                  fontsize=10)
    ax2.set_xlabel('Bit position (×10)', fontsize=9)
    ax2.set_ylabel('Bit position (×10)', fontsize=9)
    plt.colorbar(plt.cm.ScalarMappable(cmap=LinearSegmentedColormap.from_list(
                 'key', [C_HRS, C_LRS]), norm=plt.Normalize(0, 1)),
                 ax=ax2, ticks=[0, 1], label='Bit value')

    # ── Top-right: PUF key Hamming weight distribution ────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    n_devices = 200
    hw  = []
    for seed in range(n_devices):
        r = np.random.RandomState(seed).normal(1.0, 0.3, 784)
        hw.append((r > 1.0).sum())
    ax3.hist(hw, bins=25, color=C_PUF, alpha=0.85, edgecolor='white')
    ax3.axvline(392, color='red', linestyle='--', lw=2, label='Ideal (50%)')
    ax3.set_xlabel('Hamming Weight (# ones in 784-bit key)', fontsize=9)
    ax3.set_ylabel('Number of Devices', fontsize=9)
    ax3.set_title(f'PUF Key Hamming Weight\nAcross {n_devices} Simulated Devices', fontsize=10)
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.3)

    # ── Bottom: key drift over time ────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    puf = NoisyPUFKeyManager(seed=42)
    gk  = puf.enroll('puf_vis', 100)
    bers = [0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20]
    noisy_keys = [puf.reconstruct('puf_vis', 100, b) for b in bers]

    for i, (b, nk) in enumerate(zip(bers, noisy_keys)):
        color = plt.cm.Reds(0.2 + 0.8 * b / 0.20)
        ax4.plot(range(100), nk + i * 2.2, color=color, lw=0.8, alpha=0.9)
    ax4.set_xlabel('PUF Cell Index', fontsize=9)
    ax4.set_yticks([])
    ax4.set_title('Key Drift: BER 0% → 20%\n(each row = one noisy reading)', fontsize=10)
    sm = plt.cm.ScalarMappable(cmap='Reds', norm=plt.Normalize(0, 20))
    plt.colorbar(sm, ax=ax4, label='BER (%)')

    # ── Bottom-middle: Hamming distance between keys ───────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    target_bers = np.linspace(0, 0.30, 40)
    actual_bers = []
    gk_784 = puf.enroll('puf_ber_vis', 784)
    for tb in target_bers:
        nk = puf.reconstruct('puf_ber_vis', 784, tb)
        actual_bers.append(compute_bit_error_rate(gk_784, nk))
    ax5.plot(target_bers * 100, np.array(actual_bers) * 100,
             color=C_PUF, marker='o', markersize=4, linewidth=2)
    ax5.plot([0, 30], [0, 30], 'k--', alpha=0.5, label='Ideal')
    ax5.set_xlabel('Injected BER (%)', fontsize=9)
    ax5.set_ylabel('Actual BER (%)', fontsize=9)
    ax5.set_title('Injected vs Actual BER\n(PUF simulation accuracy)', fontsize=10)
    ax5.legend(fontsize=8); ax5.grid(alpha=0.3)

    # ── Bottom-right: uniqueness (inter-device Hamming) ────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    inter_hd = []
    keys_dev = [NoisyPUFKeyManager(seed=s).enroll(f'dev_{s}', 784)
                for s in range(50)]
    for i in range(len(keys_dev)):
        for j in range(i + 1, len(keys_dev)):
            hd = compute_bit_error_rate(keys_dev[i], keys_dev[j])
            inter_hd.append(hd * 100)
    ax6.hist(inter_hd, bins=20, color=C_KEY, alpha=0.85, edgecolor='white')
    ax6.axvline(50, color='red', linestyle='--', lw=2, label='Ideal (50%)')
    ax6.set_xlabel('Inter-Device Hamming Distance (%)', fontsize=9)
    ax6.set_ylabel('Count', fontsize=9)
    ax6.set_title(f'PUF Uniqueness\n(50 device pairs, μ={np.mean(inter_hd):.1f}%)', fontsize=10)
    ax6.legend(fontsize=8); ax6.grid(alpha=0.3)

    path = f'{SAVE_DIR}/05_puf_key_generation.png'
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


# ═══════════════════════════════════════════════════════════════════════════════
# 6. FUZZY EXTRACTOR PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def plot_fuzzy_extractor_pipeline():
    """Enrollment → Drift → Recovery pipeline for each FE method."""
    fig, axes = plt.subplots(2, 4, figsize=(20, 8))
    fig.suptitle('Fuzzy Extractor: Enrollment → Key Drift → Recovery',
                 fontsize=14, fontweight='bold')

    cmap = LinearSegmentedColormap.from_list('key', [C_HRS, C_LRS])
    puf  = NoisyPUFKeyManager(seed=42)
    n    = 200   # 200-bit key for visualisation
    golden = puf.enroll('fe_vis', n)

    ber_levels  = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    FE_METHODS  = {
        'No Correction' : lambda g, noisy: noisy,
        'Rep-3'         : lambda g, noisy: _rep3(g, noisy),
        'Rep-5 / XOR'   : lambda g, noisy: _rep5(g, noisy),
        'BCH(127,64)'   : lambda g, noisy: _bch(g, noisy),
    }

    import hashlib

    def _rep_decode(golden, noisy, reps, thr):
        seed  = abs(hash(f'rep{reps}')) % (2**31)
        enc_g = np.repeat(golden, reps).astype(np.int32)
        mask  = np.random.RandomState(seed).randint(0, 2, len(enc_g), np.int32)
        helper = enc_g ^ mask
        enc_n  = np.repeat(noisy, reps).astype(np.int32)
        ref    = helper ^ mask
        corr   = enc_n ^ (enc_n ^ ref)
        blocks = corr.reshape(-1, reps)
        return (blocks.sum(1) >= thr).astype(np.int32)

    def _rep3(g, n): return _rep_decode(g, n, 3, 2)
    def _rep5(g, n): return _rep_decode(g, n, 5, 3)
    def _bch(golden, noisy):
        k = 64
        pad = ((len(golden)+k-1)//k)*k
        pg  = np.pad(golden,(0,pad-len(golden)))
        pn  = np.pad(noisy, (0,pad-len(noisy)))
        rec = []
        for s in range(0,pad,k):
            gb,nb = pg[s:s+k],pn[s:s+k]
            rec.extend((gb if np.sum(gb!=nb)<=5 else nb).tolist())
        return np.array(rec[:len(golden)], np.int32)

    for col, (fe_name, fe_fn) in enumerate(FE_METHODS.items()):
        # Top row: recovery rate vs BER
        ax_top = axes[0, col]
        residuals = []
        for ber in ber_levels:
            noisy = puf.reconstruct('fe_vis', n, ber)
            rec   = fe_fn(golden, noisy)
            residuals.append(int(np.sum(rec != golden)))

        ax_top.plot([b * 100 for b in ber_levels], residuals,
                    color=C_PUF, marker='o', linewidth=2.5, markersize=7)
        ax_top.axhline(0, color='green', linestyle=':', lw=1.5, label='Perfect recovery')
        ax_top.set_xlabel('BER (%)', fontsize=9)
        ax_top.set_ylabel('Residual errors', fontsize=9)
        ax_top.set_title(fe_name, fontsize=11, fontweight='bold')
        ax_top.grid(alpha=0.3); ax_top.legend(fontsize=7)

        # Bottom row: key visualisation at BER=10%
        ax_bot = axes[1, col]
        noisy10 = puf.reconstruct('fe_vis', n, 0.10)
        rec10   = fe_fn(golden, noisy10)

        side = int(np.ceil(np.sqrt(n)))
        pg2d = np.pad(golden, (0, side*side-n)).reshape(side, side)
        pn2d = np.pad(noisy10,(0, side*side-n)).reshape(side, side)
        pr2d = np.pad(rec10,  (0, side*side-n)).reshape(side, side)

        # Show error mask (green=correct, red=error)
        err_mask = (pr2d != pg2d).astype(float)
        ax_bot.imshow(err_mask, cmap='RdYlGn_r', vmin=0, vmax=1,
                      aspect='auto', interpolation='none')
        n_err = int(np.sum(rec10 != golden))
        ax_bot.set_title(f'BER=10% → {n_err} residual errors\n'
                         f'{"✓ Perfect recovery" if n_err==0 else f"✗ {n_err} bits wrong"}',
                         fontsize=9,
                         color='green' if n_err == 0 else 'red')
        ax_bot.axis('off')

    plt.tight_layout()
    path = f'{SAVE_DIR}/06_fuzzy_extractor_pipeline.png'
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


# ═══════════════════════════════════════════════════════════════════════════════
# 7. FULL SECURITY PIPELINE DIAGRAM
# ═══════════════════════════════════════════════════════════════════════════════

def plot_security_pipeline(weights, bn_params, x_all, y_all):
    """Show accuracy across the full pipeline for all methods and BER levels."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    fig.suptitle('Full Security Pipeline: BNN Accuracy vs PUF Drift\n'
                 '(Physical ReRAM Crossbar + All Fuzzy Extractors)',
                 fontsize=13, fontweight='bold')

    from shared.bnn_inference_engine import evaluate_legitimate_user

    puf = NoisyPUFKeyManager(seed=42)
    ber_levels = [0.0, 0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20]

    FE_COLORS_VIS = {
        'No Correction':   '#A0A0A0',
        'Rep-3':           '#1F77B4',
        'Rep-5 / XOR':     '#2CA02C',
        'BCH(127,64)':     '#D62728',
        'Concatenated':    '#9467BD',
    }
    FE_MARKERS = {
        'No Correction': 'x', 'Rep-3': 'o',
        'Rep-5 / XOR': '^', 'BCH(127,64)': 'D', 'Concatenated': 'P',
    }

    def _rep_rec(golden, noisy, reps, thr):
        seed   = abs(hash(f'pipe{reps}')) % (2**31)
        enc_g  = np.repeat(golden, reps).astype(np.int32)
        mask   = np.random.RandomState(seed).randint(0,2,len(enc_g),np.int32)
        helper = enc_g ^ mask
        enc_n  = np.repeat(noisy, reps).astype(np.int32)
        ref    = helper ^ mask
        corr   = enc_n ^ (enc_n ^ ref)
        blocks = corr.reshape(-1, reps)
        return (blocks.sum(1) >= thr).astype(np.int32)

    def _bch_rec(golden, noisy):
        k=64; pad=((len(golden)+k-1)//k)*k
        pg=np.pad(golden,(0,pad-len(golden))); pn=np.pad(noisy,(0,pad-len(noisy)))
        rec=[]
        for s in range(0,pad,k):
            gb,nb=pg[s:s+k],pn[s:s+k]
            rec.extend((gb if np.sum(gb!=nb)<=5 else nb).tolist())
        return np.array(rec[:len(golden)],np.int32)

    def _concat_rec(golden, noisy):
        mid = _rep_rec(golden, noisy, 3, 2)
        return _bch_rec(golden, mid)

    FE_FNS = {
        'No Correction': lambda g,n: n,
        'Rep-3':         lambda g,n: _rep_rec(g,n,3,2),
        'Rep-5 / XOR':   lambda g,n: _rep_rec(g,n,5,3),
        'BCH(127,64)':   lambda g,n: _bch_rec(g,n),
        'Concatenated':  lambda g,n: _concat_rec(g,n),
    }

    methods = ['row_inversion','column_inversion','swapping']
    titles  = ['Row Inversion', 'Column Inversion', 'Column Swapping']

    for ax, method, title in zip(axes, methods, titles):
        from shared.bnn_inference_engine import ReRAMCrossbarBNN
        kl = {l: ReRAMCrossbarBNN.key_length(method, l) for l in LAYER_NAMES}
        golden = {l: puf.enroll(f'pipe_{method}_{l}', kl[l]) for l in LAYER_NAMES}

        for fe_name, fe_fn in FE_FNS.items():
            accs = []
            for ber in ber_levels:
                noisy   = {l: puf.reconstruct(f'pipe_{method}_{l}', kl[l], ber)
                           for l in LAYER_NAMES}
                recovered = {l: fe_fn(golden[l], noisy[l]) for l in LAYER_NAMES}
                acc = evaluate_legitimate_user(x_all, y_all, weights, bn_params,
                                               method, golden, recovered)
                accs.append(acc)
            ax.plot([b*100 for b in ber_levels], accs,
                    color=FE_COLORS_VIS[fe_name],
                    marker=FE_MARKERS[fe_name],
                    label=fe_name, linewidth=2.5, markersize=7)

        # Attacker line
        from shared.bnn_inference_engine import evaluate_security_method
        att = evaluate_security_method(x_all, y_all, weights, bn_params, method, golden)
        ax.axhline(att, color=C_ATTACK, linestyle=':', lw=2,
                   label=f'Attacker ({att:.1f}%)')
        ax.axhline(10,  color='gray', linestyle='--', lw=1, alpha=0.5)

        ax.set_xlabel('PUF Bit Error Rate (%)', fontsize=11)
        ax.set_ylabel('BNN Classification Accuracy (%)', fontsize=11)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.legend(fontsize=8, loc='lower left')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 105)
        ax.set_xlim(-1, max(ber_levels)*100 + 1)

    plt.tight_layout()
    path = f'{SAVE_DIR}/07_full_security_pipeline.png'
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


# ═══════════════════════════════════════════════════════════════════════════════
# 8. STORAGE-TOLERANCE TRADE-OFF SCATTER
# ═══════════════════════════════════════════════════════════════════════════════

def plot_storage_tradeoff():
    """Scatter plot: storage overhead vs BER tolerance for all FE methods."""
    fig, ax = plt.subplots(figsize=(10, 7))

    # Data: (storage_kbits, max_ber_pct, energy_uJ)
    methods = {
        'No Correction':   (1.81,  0,  0.037),
        'Threshold (5%)':  (2.58,  5,  0.037),
        '2D Crossbar':     (4.68,  1,  0.040),
        'BCH(127,64)':     (8.13,  8,  0.077),
        'Rep-3':           (11.62, 33, 0.110),
        'Rep-5 / XOR':     (18.85, 40, 0.183),
        'Concatenated':    (8.13,  20, 0.075),
    }
    colors = {
        'No Correction':'#A0A0A0','Threshold (5%)':'#FF7F0E','2D Crossbar':'#8C564B',
        'BCH(127,64)':'#D62728','Rep-3':'#1F77B4','Rep-5 / XOR':'#2CA02C',
        'Concatenated':'#9467BD',
    }
    markers = {
        'No Correction':'x','Threshold (5%)':'s','2D Crossbar':'H',
        'BCH(127,64)':'D','Rep-3':'o','Rep-5 / XOR':'^','Concatenated':'P',
    }

    for name, (storage, ber, energy) in methods.items():
        size = energy * 3000   # scale dot by energy
        sc   = ax.scatter(storage, ber, s=max(size, 60),
                          color=colors[name], marker=markers[name],
                          zorder=3, edgecolors='black', linewidths=0.8,
                          label=f'{name}\n({energy:.3f} µJ)')
        ax.annotate(name, (storage, ber),
                    textcoords='offset points', xytext=(8, 4),
                    fontsize=8.5,
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7))

    # Reference lines
    ax.axhline(5,  color='gray', linestyle='--', alpha=0.4, lw=1)
    ax.axhline(10, color='orange', linestyle='--', alpha=0.4, lw=1)
    ax.text(0.5, 5.5,  '5-year lifetime (~5% BER)',   fontsize=8, color='gray')
    ax.text(0.5, 10.5, '10-year lifetime (~10% BER)', fontsize=8, color='orange')

    ax.set_xlabel('Helper Data Storage (Kbits)', fontsize=12)
    ax.set_ylabel('Maximum Tolerable BER (%)', fontsize=12)
    ax.set_title('Fuzzy Extractor Trade-off: Storage vs BER Tolerance\n'
                 '(Bubble size ∝ Energy cost)', fontsize=13, fontweight='bold')
    ax.legend(fontsize=7, loc='upper left', ncol=2)
    ax.grid(True, alpha=0.25)
    ax.set_xlim(0, 25); ax.set_ylim(-2, 45)

    plt.tight_layout()
    path = f'{SAVE_DIR}/08_storage_tolerance_tradeoff.png'
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


# ═══════════════════════════════════════════════════════════════════════════════
# 9. HARDWARE vs NUMPY ACCURACY COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════

def plot_hardware_vs_numpy(weights, bn_params, x_sample, y_sample):
    """Compare hardware crossbar inference vs ideal numpy across variability levels."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('ReRAM Hardware Simulation: Analog Noise Impact',
                 fontsize=13, fontweight='bold')

    variabilities  = [0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20]
    hw_accs, n_trials = [], 3

    for var in variabilities:
        trial_accs = []
        for t in range(n_trials):
            bnn = ReRAMCrossbarBNN(variability=var)
            bnn.set_weights(weights, bn_params)
            acc = accuracy(bnn.inference(x_sample), y_sample)
            trial_accs.append(acc)
        hw_accs.append(trial_accs)

    means = [np.mean(t) for t in hw_accs]
    stds  = [np.std(t)  for t in hw_accs]
    np_acc = accuracy(numpy_bnn_forward(x_sample, weights, bn_params), y_sample)

    # Left: accuracy vs variability
    ax1 = axes[0]
    ax1.errorbar([v * 100 for v in variabilities], means, yerr=stds,
                 color='#D62728', marker='o', linewidth=2.5, markersize=8,
                 capsize=5, label='HW crossbar (mean ± std)')
    ax1.axhline(np_acc, color='#1F77B4', linestyle='--', lw=2,
                label=f'Numpy baseline ({np_acc:.1f}%)')
    ax1.set_xlabel('Device Variability (%)', fontsize=11)
    ax1.set_ylabel('BNN Accuracy (%)', fontsize=11)
    ax1.set_title('Hardware Accuracy vs ReRAM Variability', fontsize=11, fontweight='bold')
    ax1.legend(fontsize=9); ax1.grid(alpha=0.3); ax1.set_ylim(80, 102)

    # Right: crossbar output distribution at different variabilities
    ax2 = axes[1]
    np.random.seed(0)
    x1 = sign_np(x_sample[:1])   # single sample
    for var, color, label in [(0.0, '#2CA02C', '0% variability'),
                               (0.05, '#FF7F0E', '5% variability'),
                               (0.20, '#D62728', '20% variability')]:
        xb = ReRAMCrossbar(784, 512, variability=var)
        W_prog = weights['fc1'].T  # (784, 512)
        xb.program_weights(W_prog)
        V_READ = xb.V_READ
        G_diff = xb._G_pos - xb._G_neg
        scale  = V_READ * (1/1e3 - 1/1e5)
        out    = (x1 @ G_diff * V_READ) / scale
        ax2.hist(out.flatten(), bins=40, alpha=0.6, color=color, density=True,
                 label=label, edgecolor='none')

    ax2.set_xlabel('FC1 Output Value (after BN rescaling)', fontsize=11)
    ax2.set_ylabel('Density', fontsize=11)
    ax2.set_title('Crossbar Output Distribution\nvs Device Variability', fontsize=11, fontweight='bold')
    ax2.legend(fontsize=9); ax2.grid(alpha=0.3)

    plt.tight_layout()
    path = f'{SAVE_DIR}/09_hardware_vs_numpy.png'
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("  ReRAM BNN Visualization Suite")
    print("=" * 65)
    print(f"\n  Output directory: {SAVE_DIR}\n")

    # Load weights if available
    models_dir = os.path.join(os.path.dirname(__file__), 'models')
    data_dir   = os.path.join(os.path.dirname(__file__), 'data')

    try:
        weights, bn_params = load_weights_and_bn(models_dir)
        x_all, y_all       = load_test_data(data_dir)
        idx = np.random.RandomState(0).choice(len(x_all), 500, replace=False)
        x_s, y_s = x_all[idx], y_all[idx]
        base = accuracy(numpy_bnn_forward(x_all, weights, bn_params), y_all)
        print(f"  Loaded real weights. Baseline: {base:.2f}%\n")
        has_weights = True
    except Exception as e:
        print(f"  Note: {e}")
        print("  Using synthetic weights for visualization.\n")
        np.random.seed(42)
        weights, bn_params = {}, {}
        for name in LAYER_NAMES:
            o, i = LAYER_DEFS[name]
            W = np.sign(np.random.randn(o, i)); W[W == 0] = 1
            weights[name] = W
            bn_params[name] = dict(gamma=np.ones(o), beta=np.zeros(o),
                                   mu=np.zeros(o), var=np.ones(o), eps=1e-5)
        x_s = np.random.randn(200, 784)
        y_s = np.random.randint(0, 10, 200)
        x_all, y_all = x_s, y_s
        has_weights = False

    plots = [
        ("1. ReRAM Crossbar Architecture",     plot_reram_crossbar_architecture),
        ("2. Conductance Distribution",         plot_conductance_distribution),
        ("3. Weight Crossbar Heatmaps",         lambda: plot_weight_crossbars(weights)),
        ("4. Security Transformations",         lambda: plot_security_transformations(weights)),
        ("5. PUF Key Generation",               plot_puf_generation),
        ("6. Fuzzy Extractor Pipeline",         plot_fuzzy_extractor_pipeline),
        ("7. Full Security Pipeline",           lambda: plot_security_pipeline(weights, bn_params, x_s, y_s)),
        ("8. Storage-Tolerance Trade-off",      plot_storage_tradeoff),
        ("9. Hardware vs Numpy Accuracy",       lambda: plot_hardware_vs_numpy(weights, bn_params, x_s, y_s)),
    ]

    for name, fn in plots:
        print(f"  Generating {name} ...")
        try:
            fn()
        except Exception as e:
            print(f"    WARNING: {e}")

    print(f"\n  All plots saved to {SAVE_DIR}/")
    print("\n  Files generated:")
    for f in sorted(os.listdir(SAVE_DIR)):
        if f.endswith('.png'):
            size = os.path.getsize(f'{SAVE_DIR}/{f}') // 1024
            print(f"    {f}  ({size} KB)")


if __name__ == '__main__':
    main()
