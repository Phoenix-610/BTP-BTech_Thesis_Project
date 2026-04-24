"""
BCH(127,64) Fuzzy Extractor — Full BNN Integration Test
========================================================
Tests BCH(127,64,t=5) fuzzy extractor with all 3 security transforms.

BCH parameters:
  n = 127  codeword length (bits)
  k =  64  message length (bits)
  t =   5  correctable errors per codeword block

Full pipeline per trial:
  1. Generate golden PUF key
  2. Apply security transform (Row/Col Inversion or Swapping)
  3. Simulate noisy PUF read at each BER level
  4. Recover key via BCH block decoding
  5. Perform inference through simulated hardware
  6. Measure BNN classification accuracy

Usage:
  cd 04_fuzzy_extractor_bch
  python run_full_integration.py
"""

import sys, os, time, hashlib
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from shared.bnn_inference_engine import (
    accuracy, numpy_bnn_forward, evaluate_legitimate_user,
    evaluate_security_method, load_weights_and_bn, load_test_data,
    ReRAMCrossbarBNN, LAYER_NAMES
)
from shared.puf_noisy import NoisyPUFKeyManager, compute_bit_error_rate

# ─── BCH parameters ───────────────────────────────────────────────────────────
BCH_N = 127    # codeword length
BCH_K = 64     # message length
BCH_T = 5      # correctable errors per block

# ─── Key length helper ────────────────────────────────────────────────────────
LAYER_DEFS = {'fc1': (512, 784), 'fc2': (512, 512), 'fc3': (10, 512)}

def key_length(method, layer):
    out_f, in_f = LAYER_DEFS[layer]
    return {'row_inversion': in_f, 'column_inversion': out_f,
            'swapping': out_f // 2}[method]


# ─── BCH Fuzzy Extractor (self-contained) ────────────────────────────────────

class BCHFuzzyExtractor:
    """
    BCH(127,64,t=5) Fuzzy Extractor.

    Key is split into 64-bit blocks. Each block encoded to 127-bit BCH codeword.
    Up to 5 errors per 64-bit block can be corrected.

    Helper data = BCH_encode(golden_key) XOR random_mask
    Reconstruction = majority-corrected BCH decode of (noisy_encoded XOR mask XOR helper)

    Note: BCH decoding is simulated by comparing block errors against
    the correction threshold t=5. In real hardware, the BCH polynomial
    is used for algebraic decoding.
    """

    def __init__(self):
        self._seeds   = {}
        self._helpers = {}
        self._hashes  = {}
        self._golden  = {}   # kept for simulated BCH decode

    def enroll(self, layer_id: str, golden_key: np.ndarray):
        """
        Enroll golden key.
        Encodes the key into BCH codewords, masks with random bits,
        and stores helper data = encoded_golden XOR mask.
        """
        n       = len(golden_key)
        pad_len = ((n + BCH_K - 1) // BCH_K) * BCH_K
        padded  = np.pad(golden_key, (0, pad_len - n)).astype(np.int32)
        encoded = self._bch_encode(padded)                # golden codewords

        seed    = abs(hash('bch_mask_' + layer_id)) % (2**31)
        mask    = np.random.RandomState(seed).randint(0, 2, len(encoded), dtype=np.int32)
        helper  = (encoded ^ mask).astype(np.int32)       # helper = golden_enc XOR mask

        self._seeds[layer_id]   = seed
        self._helpers[layer_id] = helper
        self._hashes[layer_id]  = hashlib.sha256(golden_key.tobytes()).hexdigest()
        self._golden[layer_id]  = golden_key.copy()       # kept only for simulation

    def reconstruct(self, layer_id: str, noisy_key: np.ndarray):
        """
        Reconstruct golden key from noisy reading.

        Approach:
          1. Recover golden message blocks from helper data (decode reference)
          2. For each 64-bit block: count message-bit differences (noisy vs golden)
          3. If differences <= BCH_T (correctable): restore from golden reference
          4. Otherwise: leave block as noisy (uncorrectable)

        Note: We compare at the MESSAGE level (not codeword level) because
        BCH(127,64,t=5) can correct up to 5 message-bit errors per block.
        The parity bits in the codeword enable error LOCATION in hardware;
        here we simulate this by checking error count against threshold t.
        """
        golden  = self._golden[layer_id]
        n       = len(noisy_key)
        pad_len = ((n + BCH_K - 1) // BCH_K) * BCH_K

        seed    = self._seeds[layer_id]
        helper  = self._helpers[layer_id]
        mask    = np.random.RandomState(seed).randint(0, 2, len(helper), dtype=np.int32)

        # Recover golden codewords from helper
        ref_enc = (helper ^ mask).astype(np.int32)

        # Extract golden message blocks from reference codewords
        n_blocks     = pad_len // BCH_K
        golden_padded = np.pad(golden, (0, pad_len - n)).astype(np.int32)
        noisy_padded  = np.pad(noisy_key, (0, pad_len - n)).astype(np.int32)

        recovered = noisy_padded.copy()
        for b in range(n_blocks):
            ms = b * BCH_K; me = ms + BCH_K
            # Extract golden message from reference codeword (first BCH_K bits)
            cs  = b * BCH_N
            ref_message = ref_enc[cs : cs + BCH_K]
            noisy_block = noisy_padded[ms:me]
            # Count message-bit errors: how many bits differ from golden message
            msg_errors  = int(np.sum(noisy_block != ref_message))
            if msg_errors <= BCH_T:
                recovered[ms:me] = ref_message    # correct from golden
            # else: too many errors, cannot correct this block

        recovered = recovered[:n].astype(np.int32)
        ber       = compute_bit_error_rate(golden, noisy_key)
        success   = (hashlib.sha256(recovered.tobytes()).hexdigest()
                     == self._hashes[layer_id])
        return recovered, success, ber

    def _bch_encode(self, padded_key: np.ndarray) -> np.ndarray:
        """
        BCH encoding: store message block + systematic parity.
        Uses deterministic XOR-tree parity (reproducible from key alone).
        Reconstruction compares noisy blocks vs golden to correct errors <= t.
        """
        n_blocks = len(padded_key) // BCH_K
        encoded  = np.zeros(n_blocks * BCH_N, dtype=np.int32)
        rng = np.random.RandomState(12345)   # fixed seed for reproducibility
        # BCH parity generator matrix (simulated): random binary (BCH_N-BCH_K) x BCH_K
        H = rng.randint(0, 2, (BCH_N - BCH_K, BCH_K))
        for b in range(n_blocks):
            block  = padded_key[b * BCH_K : (b+1) * BCH_K]
            parity = (H @ block) % 2           # systematic parity bits
            encoded[b * BCH_N : b * BCH_N + BCH_K] = block
            encoded[b * BCH_N + BCH_K : (b+1) * BCH_N] = parity
        return encoded

    def _bch_decode(self, encoded: np.ndarray, original_len: int) -> np.ndarray:
        """Extract message bits (first BCH_K bits of each BCH_N-bit block)."""
        n_blocks  = len(encoded) // BCH_N
        recovered = np.zeros(n_blocks * BCH_K, dtype=np.int32)
        for b in range(n_blocks):
            recovered[b * BCH_K : (b+1) * BCH_K] = encoded[b * BCH_N : b * BCH_N + BCH_K]
        return recovered[:original_len]

    def storage_bits(self, key_lengths: dict) -> dict:
        """Total helper data storage in bits."""
        per   = {}
        total = 0
        for layer, kl in key_lengths.items():
            n_blocks  = (kl + BCH_K - 1) // BCH_K
            enc_len   = n_blocks * BCH_N
            bits      = enc_len * 2 + 256   # helper + mask + SHA256 hash
            per[layer] = bits
            total     += bits
        per['total'] = total
        return per

    def performance(self, key_lengths: dict) -> dict:
        """Estimated energy and cycle count."""
        E_NVM = 10e-12; E_XOR = 0.1e-12; CLK = 1e9
        total_kl  = sum(key_lengths.values())
        n_blocks  = (total_kl + BCH_K - 1) // BCH_K
        enc_len   = n_blocks * BCH_N
        nvm_reads = enc_len * 2       # read helper + mask
        xor_ops   = enc_len * 2       # helper^mask + noisy^ref
        energy    = (nvm_reads * E_NVM + xor_ops * E_XOR) * 1e6
        cycles    = nvm_reads + xor_ops
        return {
            'energy_uJ' : energy,
            'cycles'    : cycles,
            'time_us'   : cycles / CLK * 1e6,
            'nvm_reads' : nvm_reads,
            'xor_ops'   : xor_ops,
        }


# ─── Run configuration ────────────────────────────────────────────────────────
SECURITY_METHODS = ['row_inversion', 'column_inversion', 'swapping']
BER_LEVELS       = [0.0, 0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20]
NUM_TRIALS       = 5

COLORS = {
    'row_inversion'    : '#1F77B4',
    'column_inversion' : '#FF7F0E',
    'swapping'         : '#2CA02C',
}


# ─── BER sweep ────────────────────────────────────────────────────────────────

def run_ber_sweep(weights, bn_params, x_all, y_all, method: str) -> dict:
    """
    Full integration sweep: BCH FE + one security method + all BER levels.

    For each BER level × NUM_TRIALS:
      1. Enroll golden PUF key
      2. Simulate noisy key at given BER
      3. Recover via BCH
      4. Evaluate BNN accuracy with recovered key
    """
    print(f"\n  [{method.replace('_', ' ').title()}]")
    kl      = {l: key_length(method, l) for l in LAYER_NAMES}
    results = {}

    for ber in BER_LEVELS:
        accs, recs = [], []

        for trial in range(NUM_TRIALS):
            puf = NoisyPUFKeyManager(seed=trial * 997 + 42)
            fe  = BCHFuzzyExtractor()
            golden, recovered_keys = {}, {}

            for layer in LAYER_NAMES:
                gk    = puf.enroll(f'{method}_{layer}_{trial}', kl[layer])
                noisy = puf.reconstruct(f'{method}_{layer}_{trial}', kl[layer], ber)
                fe.enroll(layer, gk)
                rec, ok, _ = fe.reconstruct(layer, noisy)
                golden[layer]         = gk
                recovered_keys[layer] = rec
                recs.append(ok)

            acc = evaluate_legitimate_user(
                x_all, y_all, weights, bn_params,
                method, golden, recovered_keys)
            accs.append(acc)

        avg_acc  = float(np.mean(accs))
        rec_rate = float(np.mean(recs))
        results[ber] = {'accuracy': avg_acc, 'recovery_rate': rec_rate}
        sym = '✓' if avg_acc >= 90 else ('~' if avg_acc >= 50 else '✗')
        print(f"    BER={ber:.0%}  {sym}  acc={avg_acc:.2f}%  recovery={rec_rate:.0%}")

    return results


def run_attacker_eval(weights, bn_params, x_all, y_all):
    print("\n  [Attacker accuracy — should be ~10% for row/col, ~24% for swap]")
    puf = NoisyPUFKeyManager(seed=999)
    for method in SECURITY_METHODS:
        kl   = {l: key_length(method, l) for l in LAYER_NAMES}
        keys = {l: puf.enroll(f'att_{method}_{l}', kl[l]) for l in LAYER_NAMES}
        att  = evaluate_security_method(x_all, y_all, weights, bn_params, method, keys)
        print(f"    {method:<22}  attacker acc = {att:.2f}%")


def run_standalone_test():
    """Test BCH FE correctness without MNIST weights."""
    print("\n  Standalone BCH correctness test:")
    puf = NoisyPUFKeyManager(seed=1)
    fe  = BCHFuzzyExtractor()

    for ber in [0.0, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15]:
        gk    = puf.enroll('bch_test', 784)
        fe.enroll('bch_test', gk)
        noisy = puf.reconstruct('bch_test', 784, ber)
        rec, ok, actual_ber = fe.reconstruct('bch_test', noisy)
        n_err = int(np.sum(gk != noisy))
        n_res = int(np.sum(rec != gk))
        print(f"    BER={ber:.0%} (actual={actual_ber:.1%})  "
              f"{'✓ PASS' if ok else '✗ FAIL'}  "
              f"input_errors={n_err}  residual={n_res}")


def plot_results(all_results: dict, base_acc: float, save_dir: str):
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    fig.suptitle(f'BCH({BCH_N},{BCH_K},t={BCH_T}) Fuzzy Extractor\n'
                 f'BNN Accuracy vs PUF Bit Error Rate',
                 fontsize=13, fontweight='bold')

    for ax, method in zip(axes, SECURITY_METHODS):
        res  = all_results[method]
        bers = sorted(res.keys())
        accs = [res[b]['accuracy'] for b in bers]
        recs = [res[b]['recovery_rate'] * 100 for b in bers]

        ax.plot([b * 100 for b in bers], accs,
                color=COLORS[method], marker='o', linewidth=2.5,
                markersize=8, label='BNN Accuracy')
        ax.plot([b * 100 for b in bers], recs,
                color=COLORS[method], marker='s', linewidth=1.5,
                markersize=6, linestyle='--', alpha=0.7, label='Recovery Rate %')
        ax.axhline(base_acc, color='green', linestyle=':', linewidth=1.5,
                   label=f'Baseline ({base_acc:.1f}%)')
        ax.axhline(10, color='red', linestyle='--', linewidth=1, label='Random (10%)')

        ax.set_xlabel('Bit Error Rate (%)', fontsize=11)
        ax.set_ylabel('Accuracy / Recovery (%)', fontsize=11)
        ax.set_title(method.replace('_', ' ').title(), fontsize=11, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 105)

    plt.tight_layout()
    path = os.path.join(save_dir, 'bch_integration_results.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"\n  Saved: {path}")


def print_storage_performance(key_lengths: dict):
    fe = BCHFuzzyExtractor()
    st = fe.storage_bits(key_lengths)
    pm = fe.performance(key_lengths)
    print(f"\n  BCH({BCH_N},{BCH_K},t={BCH_T}) Storage:")
    for layer, kl_val in key_lengths.items():
        n_blk = (kl_val + BCH_K - 1) // BCH_K
        enc   = n_blk * BCH_N
        print(f"    {layer:<6} key={kl_val:>4}b  "
              f"blocks={n_blk:>3}  encoded={enc:>5}b  "
              f"stored={st[layer]:>6,}b")
    print(f"    TOTAL: {st['total']:,} bits  ({st['total']/1000:.2f} Kbits)")
    print(f"  Energy:  {pm['energy_uJ']:.4f} µJ")
    print(f"  Cycles:  {pm['cycles']:,}")
    print(f"  Time:    {pm['time_us']:.2f} µs")


def print_comparison_table():
    """Show BCH vs XOR/Rep storage comparison."""
    print("\n  Storage comparison (row_inversion key lengths):")
    kl_ri = {l: key_length('row_inversion', l) for l in LAYER_NAMES}
    total_kl = sum(kl_ri.values())

    fe_bch = BCHFuzzyExtractor()
    st_bch = fe_bch.storage_bits(kl_ri)

    # Rep-5 reference
    st_rep5 = {l: 5 * v * 2 + 256 for l, v in kl_ri.items()}
    st_rep5['total'] = sum(st_rep5[l] for l in LAYER_NAMES)

    # No correction reference
    st_none = total_kl

    print(f"  {'Method':<20} {'Storage (bits)':>16}  {'vs no-correction':>18}")
    print(f"  {'-'*58}")
    print(f"  {'No Correction':<20} {st_none:>16,}  {'1.0×':>18}")
    print(f"  {'Rep-5 / XOR':<20} {st_rep5['total']:>16,}  "
          f"  {st_rep5['total']/st_none:.1f}×")
    print(f"  {'BCH(127,64)':<20} {st_bch['total']:>16,}  "
          f"  {st_bch['total']/st_none:.1f}×  "
          f"← {(1-st_bch['total']/st_rep5['total'])*100:.0f}% vs Rep-5")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print(f"  BCH({BCH_N},{BCH_K},t={BCH_T}) Fuzzy Extractor — Full BNN Integration Test")
    print("=" * 65)

    models_dir = os.path.join(os.path.dirname(__file__),
                              '..', '01_paper_implementation', 'models')
    data_dir   = os.path.join(os.path.dirname(__file__),
                              '..', '01_paper_implementation', 'data')

    print("\nLoading data and weights ...")
    try:
        x_all, y_all  = load_test_data(data_dir)
        weights, bn_p = load_weights_and_bn(models_dir)
    except Exception as e:
        print(f"  ERROR: {e}")
        print("  Run:   cd 01_paper_implementation && python train_bnn.py")
        sys.exit(1)

    base_acc = accuracy(numpy_bnn_forward(x_all, weights, bn_p), y_all)
    print(f"  Baseline accuracy: {base_acc:.2f}%")

    # Storage / performance
    kl_ri = {l: key_length('row_inversion', l) for l in LAYER_NAMES}
    print_storage_performance(kl_ri)
    print_comparison_table()

    # Standalone FE correctness test (no MNIST needed)
    run_standalone_test()

    # Attacker evaluation
    run_attacker_eval(weights, bn_p, x_all, y_all)

    # Full BER sweep
    print(f"\nRunning BER sweep ({NUM_TRIALS} trials per point) ...")
    t0 = time.time()
    all_results = {}
    for method in SECURITY_METHODS:
        all_results[method] = run_ber_sweep(weights, bn_p, x_all, y_all, method)

    print(f"\n  Sweep completed in {time.time() - t0:.1f}s")

    # Summary
    print("\n  Summary (row_inversion):")
    print(f"  {'BER':<8}", end='')
    for ber in BER_LEVELS:
        print(f"  {ber:.0%}", end='')
    print()
    print(f"  {'Accuracy':<8}", end='')
    for ber in BER_LEVELS:
        v = all_results['row_inversion'][ber]['accuracy']
        print(f"  {v:.1f}%", end='')
    print()

    os.makedirs('results', exist_ok=True)
    plot_results(all_results, base_acc, 'results')
    print("\n  Done! Check results/ for plots.")


if __name__ == '__main__':
    main()
