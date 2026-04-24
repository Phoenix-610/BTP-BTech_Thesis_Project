"""
Repetition-3 Fuzzy Extractor with Full ReRAM BNN Integration
=============================================================
Fuzzy extractor using Repetition-3 error correction code.

Key Properties:
  - Each bit repeated 3 times  →  can correct 1 error per block (33% BER per block)
  - Overall BER tolerance: ~10-12%
  - Storage overhead: 3× per layer

Security + BNN integration:
  Supports Row Inversion, Column Inversion, and Swapping for each layer.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import hashlib
import time

# ── shared utilities ──────────────────────────────────────────────────────────
try:
    from shared.bnn_inference_engine import (
        sign_np, accuracy, numpy_bnn_forward,
        evaluate_security_method, evaluate_legitimate_user,
        load_weights_and_bn, load_test_data,
        ReRAMCrossbarBNN
    )
except ImportError:
    # Allow standalone usage
    pass

from utils.puf_noisy import NoisyPUFKeyManager, compute_bit_error_rate


# ═════════════════════════════════════════════════════════════════════════════
# REPETITION-3 ECC
# ═════════════════════════════════════════════════════════════════════════════

class Rep3Code:
    """
    Repetition-3 error correcting code.
    Each bit repeated 3 times; majority vote decodes.
    Corrects up to 1 error per 3-bit block.
    """

    @staticmethod
    def encode(key: np.ndarray) -> np.ndarray:
        return np.repeat(key, 3)

    @staticmethod
    def decode(codeword: np.ndarray) -> np.ndarray:
        blocks = codeword.reshape(-1, 3)
        return (blocks.sum(axis=1) >= 2).astype(np.int32)

    @staticmethod
    def correct_from_syndrome(noisy_encoded, helper, mask):
        """
        Recover original encoded key using helper data and mask.
        reference = helper XOR mask  (original encoded key)
        corrected  = noisy XOR syndrome
        """
        reference = helper ^ mask
        syndrome  = noisy_encoded ^ reference
        corrected = noisy_encoded ^ syndrome
        return corrected


# ═════════════════════════════════════════════════════════════════════════════
# FUZZY EXTRACTOR
# ═════════════════════════════════════════════════════════════════════════════

class Rep3FuzzyExtractor:
    """
    Fuzzy Extractor using Repetition-3 code.

    Storage per layer:
        helper data : 3 × key_len bits
        mask        : 3 × key_len bits
        hash        : 256 bits
        Total       : 6 × key_len + 256 bits
    """

    def __init__(self):
        self.enrolled    = {}   # layer_id → golden key
        self.helper_data = {}   # layer_id → helper
        self.masks       = {}   # layer_id → mask
        self.hashes      = {}   # layer_id → sha256 hash

    # ── Enrollment ────────────────────────────────────────────────────────────

    def enroll(self, layer_id: str, golden_key: np.ndarray) -> dict:
        """
        Enrollment phase (one-time at deployment).

        Args:
            layer_id:   layer name, e.g. 'fc1'
            golden_key: binary PUF key from enrollment read

        Returns:
            helper_data dict (to be stored securely)
        """
        self.enrolled[layer_id] = golden_key.copy()

        # Encode with Rep-3
        encoded = Rep3Code.encode(golden_key)

        # Random mask (stored alongside helper)
        mask = np.random.randint(0, 2, len(encoded), dtype=np.int32)
        helper = (encoded ^ mask).astype(np.int32)

        # Store
        self.helper_data[layer_id] = helper
        self.masks[layer_id]       = mask
        self.hashes[layer_id]      = hashlib.sha256(
            golden_key.tobytes()).hexdigest()

        return {'helper': helper, 'mask': mask, 'hash': self.hashes[layer_id]}

    # ── Reconstruction ────────────────────────────────────────────────────────

    def reconstruct(self, layer_id: str, noisy_key: np.ndarray) -> tuple:
        """
        Reconstruction phase (at every inference).

        Args:
            layer_id:  layer name
            noisy_key: PUF key read with bit errors

        Returns:
            (recovered_key, success, ber)
        """
        golden = self.enrolled[layer_id]
        helper = self.helper_data[layer_id]
        mask   = self.masks[layer_id]

        ber = compute_bit_error_rate(golden, noisy_key)

        # Encode noisy key
        noisy_encoded = Rep3Code.encode(noisy_key)

        # Correct via syndrome
        corrected_encoded = Rep3Code.correct_from_syndrome(noisy_encoded, helper, mask)

        # Decode
        recovered = Rep3Code.decode(corrected_encoded)

        # Verify hash
        expected_hash = self.hashes[layer_id]
        actual_hash   = hashlib.sha256(recovered.tobytes()).hexdigest()
        success = (actual_hash == expected_hash)

        return recovered, success, ber

    # ── Storage statistics ────────────────────────────────────────────────────

    def storage_bits(self, key_lengths: dict) -> dict:
        """Return storage breakdown."""
        total = 0
        per_layer = {}
        for layer, kl in key_lengths.items():
            encoded_len = 3 * kl
            bits = encoded_len * 2 + 256   # helper + mask + hash
            per_layer[layer] = bits
            total += bits
        per_layer['total'] = total
        return per_layer

    # ── Performance metrics ───────────────────────────────────────────────────

    def measure_performance(self, key_lengths: dict) -> dict:
        """Estimate energy and cycle counts for reconstruction."""
        ENERGY_NVM_READ = 10e-12   # 10 pJ per bit
        ENERGY_XOR      = 0.1e-12  # 0.1 pJ per op
        CYCLES_PER_OP   = 1
        CLK_HZ          = 1e9

        total_nvm_reads = 0
        total_xor_ops   = 0
        for kl in key_lengths.values():
            enc_len = 3 * kl
            total_nvm_reads += enc_len * 2   # read helper + mask
            total_xor_ops   += enc_len * 2   # helper^mask, noisy^syndrome

        energy = (total_nvm_reads * ENERGY_NVM_READ +
                  total_xor_ops   * ENERGY_XOR)
        cycles = (total_nvm_reads + total_xor_ops) * CYCLES_PER_OP
        return {
            'energy_uJ' : energy * 1e6,
            'cycles'    : cycles,
            'time_us'   : cycles / CLK_HZ * 1e6,
            'nvm_reads' : total_nvm_reads,
            'xor_ops'   : total_xor_ops,
        }


# ═════════════════════════════════════════════════════════════════════════════
# FULL INTEGRATION TEST (ReRAM BNN + Rep3 Fuzzy Extractor)
# ═════════════════════════════════════════════════════════════════════════════

def run_full_integration_test(weights, bn_params, x_all, y_all,
                               security_methods=('row_inversion', 'column_inversion', 'swapping'),
                               ber_levels=(0.0, 0.05, 0.10, 0.12),
                               num_trials=3):
    """
    Full integration: Rep3 Fuzzy Extractor + BNN security methods.

    For each security method × BER level:
      1. Generate golden PUF key
      2. Enroll into Rep3 FE
      3. Simulate noisy key with given BER
      4. Reconstruct key via Rep3
      5. Apply security transformation + evaluate BNN accuracy

    Returns: results dict
    """
    from shared.bnn_inference_engine import (
        evaluate_legitimate_user, evaluate_security_method)

    fe = Rep3FuzzyExtractor()
    puf = NoisyPUFKeyManager(seed=42)

    results = {}

    for method in security_methods:
        print(f"\n  [{method}]")
        key_lengths = {l: ReRAMCrossbarBNN.key_length(method, l)
                       for l in ('fc1', 'fc2', 'fc3')}
        results[method] = {}

        # Enroll golden keys
        golden_keys = {}
        for layer, kl in key_lengths.items():
            golden = puf.enroll(f'rep3_{method}_{layer}', kl)
            fe.enroll(layer, golden)
            golden_keys[layer] = golden

        # Test different BER levels
        for ber in ber_levels:
            accs = []
            rec_successes = []
            for trial in range(num_trials):
                puf_t = NoisyPUFKeyManager(seed=trial * 1000 + 7)
                golden_t = {}
                noisy_keys = {}
                for layer, kl in key_lengths.items():
                    g = puf_t.enroll(f'rep3_{method}_{layer}_{trial}', kl)
                    n = puf_t.reconstruct(f'rep3_{method}_{layer}_{trial}', kl, ber)
                    fe_t = Rep3FuzzyExtractor()
                    fe_t.enroll(layer, g)
                    recovered, success, actual_ber = fe_t.reconstruct(layer, n)
                    golden_t[layer] = g
                    noisy_keys[layer] = recovered if success else n
                    rec_successes.append(success)

                acc = evaluate_legitimate_user(x_all, y_all, weights, bn_params,
                                               method, golden_t, noisy_keys)
                accs.append(acc)

            avg = float(np.mean(accs))
            rec_rate = float(np.mean(rec_successes))
            results[method][ber] = {'accuracy': avg, 'recovery_rate': rec_rate}
            print(f"    BER={ber:.0%}  acc={avg:.2f}%  recovery={rec_rate:.0%}")

    return results


# ═════════════════════════════════════════════════════════════════════════════
# STANDALONE ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 65)
    print("  Repetition-3 Fuzzy Extractor – Standalone Test")
    print("=" * 65)

    fe  = Rep3FuzzyExtractor()
    puf = NoisyPUFKeyManager(seed=42)

    key_lengths = {'fc1': 784, 'fc2': 512, 'fc3': 512}

    # Enroll
    for layer, kl in key_lengths.items():
        golden = puf.enroll(f'rep3_{layer}', kl)
        fe.enroll(layer, golden)

    # Test BER levels
    print(f"\n  {'Layer':<6}{'BER':>6}{'Success':>10}{'Actual BER':>12}")
    print(f"  {'-'*35}")
    for ber in (0.0, 0.05, 0.10, 0.12, 0.15):
        for layer, kl in key_lengths.items():
            noisy = puf.reconstruct(f'rep3_{layer}', kl, ber)
            recovered, success, actual_ber = fe.reconstruct(layer, noisy)
            status = "✓ PASS" if success else "✗ FAIL"
            print(f"  {layer:<6}{ber:>5.0%}   {status}    {actual_ber:.1%}")

    # Storage
    storage = fe.storage_bits(key_lengths)
    print(f"\n  Storage overhead:")
    for k, v in storage.items():
        print(f"    {k:<6}: {v:,} bits  ({v/8/1024:.2f} KB)")

    # Performance
    perf = fe.measure_performance(key_lengths)
    print(f"\n  Performance:")
    print(f"    Energy : {perf['energy_uJ']:.4f} µJ")
    print(f"    Cycles : {perf['cycles']:,}")
    print(f"    Time   : {perf['time_us']:.2f} µs")
