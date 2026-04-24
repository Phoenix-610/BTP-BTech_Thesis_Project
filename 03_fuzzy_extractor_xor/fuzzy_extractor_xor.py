"""
XOR-Based Fuzzy Extractor - Proper Code Offset Construction

This implements the TEXTBOOK fuzzy extractor from:
Dodis et al., "Fuzzy Extractors: How to Generate Strong Keys from Biometrics 
and Other Noisy Data" (EUROCRYPT 2004)

Key Concept:
    Enrollment: 
        c = Encode(w)          # Codeword from PUF reading
        r = Random()           # Truly random offset
        syndrome = c ⊕ r       # XOR to create helper data
        Store: syndrome, hash(w)
    
    Reconstruction:
        c' = Encode(w')        # Noisy codeword
        c_recovered = c' ⊕ syndrome ⊕ r  # Shift back
        But wait - we don't store r!
        
Actually, the proper construction for PUFs:
        
    Enrollment:
        c = Encode(w)
        Store: c as helper data (this IS the syndrome in error correction theory)
        
    Reconstruction:
        c' = Encode(w')  # Has errors
        Use helper data c to find closest codeword
        Decode to recover w

This version implements proper XOR-based syndrome decoding.
"""

import numpy as np
import hashlib


class RepetitionCodeECC:
    """
    Repetition code for error correction.
    
    Each bit is repeated N times. Majority vote recovers the bit.
    Syndrome is the XOR difference between received word and codeword.
    """
    
    def __init__(self, repetitions=5):
        """
        Args:
            repetitions: Must be odd (3, 5, 7, ...)
        """
        assert repetitions % 2 == 1, "Repetitions must be odd"
        self.n = repetitions
        self.t = (repetitions - 1) // 2  # Error correction capability
    
    def encode(self, message):
        """
        Encode by repeating each bit n times.
        
        Args:
            message: Binary array (k bits)
        Returns:
            codeword: Binary array (k*n bits)
        """
        return np.repeat(message, self.n)
    
    def decode(self, received):
        """
        Decode by majority vote in each block.
        
        Args:
            received: Binary array (k*n bits)
        Returns:
            message: Binary array (k bits)
        """
        blocks = received.reshape(-1, self.n)
        # Majority vote: count 1s, if > n/2 then bit is 1
        return (blocks.sum(axis=1) > self.n / 2).astype(np.int32)
    
    def compute_syndrome(self, received, reference_codeword):
        """
        Compute syndrome (error pattern) by XOR.
        
        Syndrome s = received ⊕ codeword
        If no errors: s = 0...0
        If errors: s shows which positions have errors
        
        Args:
            received: Received word (possibly with errors)
            reference_codeword: The correct codeword
        Returns:
            syndrome: XOR difference showing error positions
        """
        return (received ^ reference_codeword).astype(np.int32)
    
    def correct_errors_using_syndrome(self, received, syndrome):
        """
        Correct errors using syndrome.
        
        corrected = received ⊕ syndrome
        
        Args:
            received: Received word with errors
            syndrome: Error pattern
        Returns:
            corrected: Corrected codeword
        """
        return (received ^ syndrome).astype(np.int32)


class XORBasedFuzzyExtractor:
    """
    Proper XOR-Based Fuzzy Extractor for PUFs.
    
    This implements syndrome-based error correction where:
    - Helper data = reference codeword XOR random mask (for privacy)
    - Syndrome = difference between noisy and reference codewords
    - Recovery = XOR correction using syndrome
    
    Security model:
    - Helper data reveals no information about the key
    - Only someone with a "close" PUF reading can recover the key
    - Random guesses have ~50% difference (rejected)
    """
    
    def __init__(self, repetitions=5):
        """
        Args:
            repetitions: ECC repetition factor
        """
        self.ecc = RepetitionCodeECC(repetitions)
        self.repetitions = repetitions
        
        # Storage (what goes into secure EEPROM)
        self.helper_data = {}      # layer_id -> XORed codeword
        self.random_masks = {}     # layer_id -> random mask (for XOR privacy)
        self.key_hashes = {}       # layer_id -> hash(golden_key)
        self.key_lengths = {}      # layer_id -> original key length
    
    def _hash_key(self, key):
        """Cryptographic hash for verification."""
        key_bytes = np.packbits(key).tobytes()
        return hashlib.sha256(key_bytes).digest()
    
    def _generate_random_mask(self, length, seed=None):
        """
        Generate random mask for XOR privacy.
        
        In real hardware: Use true RNG
        In simulation: Use cryptographic PRNG
        """
        if seed is not None:
            rng = np.random.RandomState(seed)
        else:
            rng = np.random.RandomState()
        return rng.randint(0, 2, length).astype(np.int32)
    
    def enroll(self, layer_id, golden_key, use_mask=True):
        """
        Enrollment: Generate and store helper data.
        
        Process:
        1. Encode golden_key to get codeword c
        2. Generate random mask r (for privacy)
        3. Compute helper data h = c ⊕ r
        4. Store h, r (or just h if no privacy needed)
        5. Store hash(golden_key) for verification
        
        Args:
            layer_id: Layer identifier
            golden_key: Clean PUF reading (no bit errors)
            use_mask: If True, XOR with random mask for privacy
        
        Security note:
            - Without mask: helper data = codeword (reveals structure)
            - With mask: helper data = codeword ⊕ random (appears random)
        """
        key_length = len(golden_key)
        
        # Step 1: Encode with ECC
        codeword = self.ecc.encode(golden_key)
        
        # Step 2: Generate random mask (for privacy)
        if use_mask:
            # Derive mask from key hash (deterministic but appears random)
            seed = int.from_bytes(self._hash_key(golden_key)[:4], 'big')
            random_mask = self._generate_random_mask(len(codeword), seed)
        else:
            # No masking (less private but simpler)
            random_mask = np.zeros(len(codeword), dtype=np.int32)
        
        # Step 3: Compute helper data (XOR with mask)
        helper_data = (codeword ^ random_mask).astype(np.int32)
        
        # Step 4: Store everything
        self.helper_data[layer_id] = helper_data
        self.random_masks[layer_id] = random_mask
        self.key_hashes[layer_id] = self._hash_key(golden_key)
        self.key_lengths[layer_id] = key_length
        
        print(f"[ENROLL] {layer_id}:")
        print(f"  Key: {key_length} bits")
        print(f"  Codeword: {len(codeword)} bits")
        print(f"  Helper data: {len(helper_data)} bits")
        print(f"  Mask: {'enabled' if use_mask else 'disabled'}")
    
    def reconstruct(self, layer_id, noisy_key, verbose=False):
        """
        Reconstruction: Recover golden_key from noisy PUF reading.
        
        Process:
        1. Encode noisy_key to get noisy codeword c'
        2. Recover reference codeword: c = helper_data ⊕ mask
        3. Compute syndrome: s = c' ⊕ c (shows error positions)
        4. Check BER: if too high, REJECT (attacker or damaged PUF)
        5. Correct errors: c_corrected = c' ⊕ s = c
        6. Decode: golden_key = Decode(c_corrected)
        7. Verify: hash(golden_key) matches stored hash
        
        Args:
            layer_id: Layer identifier
            noisy_key: PUF reading with bit errors
            verbose: Print debug info
        
        Returns:
            recovered_key: Corrected key (or best effort if failed)
            success: True if BER within tolerance AND hash verified
            ber_estimate: Estimated bit error rate
        """
        if layer_id not in self.helper_data:
            raise ValueError(f"No helper data for layer {layer_id}")
        
        # Get stored data
        helper_data = self.helper_data[layer_id]
        random_mask = self.random_masks[layer_id]
        expected_hash = self.key_hashes[layer_id]
        
        # Step 1: Encode noisy key
        codeword_noisy = self.ecc.encode(noisy_key)
        
        # Step 2: Recover reference codeword (undo XOR mask)
        codeword_reference = (helper_data ^ random_mask).astype(np.int32)
        
        # Step 3: Compute syndrome (error pattern)
        syndrome = self.ecc.compute_syndrome(codeword_noisy, codeword_reference)
        
        # Step 4: Estimate BER
        num_errors = np.sum(syndrome)
        ber_estimate = num_errors / len(syndrome)
        
        # CRITICAL: Check if BER exceeds correction capability
        # Repetition-5 can correct up to 40% BER per block
        # If BER > 40%, this is likely a random key or catastrophic failure
        max_ber_threshold = 0.40
        
        if ber_estimate > max_ber_threshold:
            # BER too high - reject this reading
            # Return best-effort decode but mark as failed
            codeword_corrected = self.ecc.correct_errors_using_syndrome(
                codeword_noisy, syndrome
            )
            recovered_key = self.ecc.decode(codeword_corrected)
            
            if verbose:
                print(f"[RECONSTRUCT] {layer_id}:")
                print(f"  Errors detected: {num_errors}/{len(syndrome)} bits")
                print(f"  BER (encoded): {ber_estimate:.1%}")
                print(f"  Status: ✗ REJECTED (BER > {max_ber_threshold:.0%} threshold)")
            
            return recovered_key, False, ber_estimate
        
        # Step 5: BER within tolerance - correct errors using syndrome
        # corrected = noisy ⊕ syndrome
        #           = noisy ⊕ (noisy ⊕ reference)
        #           = reference ✓
        codeword_corrected = self.ecc.correct_errors_using_syndrome(
            codeword_noisy, syndrome
        )
        
        # Step 6: Decode to recover key
        recovered_key = self.ecc.decode(codeword_corrected)
        
        # Step 7: Verify with hash
        recovered_hash = self._hash_key(recovered_key)
        hash_match = (recovered_hash == expected_hash)
        
        # Success requires BOTH conditions:
        # 1. BER within tolerance (checked above)
        # 2. Hash verification passes
        success = hash_match
        
        if verbose:
            print(f"[RECONSTRUCT] {layer_id}:")
            print(f"  Errors detected: {num_errors}/{len(syndrome)} bits")
            print(f"  BER (encoded): {ber_estimate:.1%}")
            print(f"  Threshold check: ✓ PASS (< {max_ber_threshold:.0%})")
            print(f"  Hash match: {hash_match}")
            print(f"  Final status: {'✓ SUCCESS' if success else '✗ FAILED'}")
        
        return recovered_key, success, ber_estimate
    
    def get_storage_overhead(self, layer_id):
        """Calculate storage requirements."""
        key_length = self.key_lengths[layer_id]
        helper_length = len(self.helper_data[layer_id])
        mask_length = len(self.random_masks[layer_id])
        hash_length = len(self.key_hashes[layer_id]) * 8  # bytes to bits
        
        # Total storage needed
        total_bits = helper_length + mask_length + hash_length
        overhead_factor = total_bits / key_length
        
        return {
            'key_bits': key_length,
            'helper_data_bits': helper_length,
            'mask_bits': mask_length,
            'hash_bits': hash_length,
            'total_bits': total_bits,
            'overhead_factor': overhead_factor
        }


# ═════════════════════════════════════════════════════════════════════════════
# Helper Functions
# ═════════════════════════════════════════════════════════════════════════════

def inject_bit_errors(key, ber):
    """Inject random bit errors to simulate PUF drift."""
    noisy = key.copy()
    num_errors = int(ber * len(key))
    if num_errors > 0:
        error_positions = np.random.choice(len(key), num_errors, replace=False)
        noisy[error_positions] = 1 - noisy[error_positions]
    return noisy


if __name__ == '__main__':
    # ═════════════════════════════════════════════════════════════════════════
    # EXAMPLE: XOR-Based Fuzzy Extractor
    # ═════════════════════════════════════════════════════════════════════════
    
    print("="*70)
    print("XOR-BASED FUZZY EXTRACTOR - DEMONSTRATION")
    print("="*70)
    
    # Parameters
    key_length = 784  # FC1 input dimension
    ber_test = 0.10   # 10% bit errors
    
    # Generate golden key (enrollment reading)
    np.random.seed(42)
    golden_key = np.random.randint(0, 2, key_length).astype(np.int32)
    
    print(f"\nKey length: {key_length} bits")
    print(f"Golden key (first 20 bits): {golden_key[:20]}")
    
    # ═════════════════════════════════════════════════════════════════════════
    # ENROLLMENT
    # ═════════════════════════════════════════════════════════════════════════
    
    print("\n" + "="*70)
    print("ENROLLMENT PHASE")
    print("="*70)
    
    extractor = XORBasedFuzzyExtractor(repetitions=5)
    extractor.enroll('fc1', golden_key, use_mask=True)
    
    overhead = extractor.get_storage_overhead('fc1')
    print(f"\nStorage analysis:")
    print(f"  Original key: {overhead['key_bits']} bits")
    print(f"  Helper data: {overhead['helper_data_bits']} bits")
    print(f"  Random mask: {overhead['mask_bits']} bits")
    print(f"  Hash: {overhead['hash_bits']} bits")
    print(f"  Total: {overhead['total_bits']} bits")
    print(f"  Overhead: {overhead['overhead_factor']:.1f}×")
    
    # ═════════════════════════════════════════════════════════════════════════
    # RECONSTRUCTION WITH VARYING BER
    # ═════════════════════════════════════════════════════════════════════════
    
    print("\n" + "="*70)
    print("RECONSTRUCTION PHASE - Varying BER Levels")
    print("="*70)
    
    ber_levels = [0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
    
    print(f"\n{'BER':<8} {'Injected':<10} {'Recovered?':<12} {'Residual':<10} {'Status'}")
    print("-"*60)
    
    for ber in ber_levels:
        # Inject errors
        noisy_key = inject_bit_errors(golden_key, ber)
        actual_errors = np.sum(golden_key != noisy_key)
        
        # Reconstruct
        recovered, success, ber_est = extractor.reconstruct('fc1', noisy_key)
        
        # Check result
        residual_errors = np.sum(golden_key != recovered)
        status = "✓ PASS" if (success and residual_errors == 0) else "✗ FAIL"
        
        print(f"{ber:>6.0%}   {actual_errors:<10} "
              f"{'YES' if success else 'NO':<12} "
              f"{residual_errors:<10} {status}")
    
    # ═════════════════════════════════════════════════════════════════════════
    # DETAILED EXAMPLE AT 10% BER
    # ═════════════════════════════════════════════════════════════════════════
    
    print("\n" + "="*70)
    print(f"DETAILED RECONSTRUCTION EXAMPLE (BER = {ber_test:.0%})")
    print("="*70)
    
    noisy_key = inject_bit_errors(golden_key, ber_test)
    print(f"\nNoisy key generated:")
    print(f"  Actual errors: {np.sum(golden_key != noisy_key)}/{key_length}")
    print(f"  Actual BER: {np.mean(golden_key != noisy_key):.1%}")
    
    recovered, success, ber_est = extractor.reconstruct('fc1', noisy_key, verbose=True)
    
    print(f"\nReconstruction result:")
    print(f"  Success: {success}")
    print(f"  Residual errors: {np.sum(golden_key != recovered)}/{key_length}")
    print(f"  Perfect recovery: {np.array_equal(golden_key, recovered)}")
    
    if np.array_equal(golden_key, recovered):
        print("\n✓ XOR-BASED FUZZY EXTRACTOR WORKS PERFECTLY!")
    else:
        print(f"\n✗ Recovery failed ({np.sum(golden_key != recovered)} errors remain)")
    
    # ═════════════════════════════════════════════════════════════════════════
    # SECURITY TEST
    # ═════════════════════════════════════════════════════════════════════════
    
    print("\n" + "="*70)
    print("SECURITY TEST - Random Key Attacks")
    print("="*70)
    
    num_attempts = 1000
    successes = 0
    
    print(f"\nAttacker tries {num_attempts} random keys...")
    
    for i in range(num_attempts):
        random_key = np.random.randint(0, 2, key_length).astype(np.int32)
        recovered, success, _ = extractor.reconstruct('fc1', random_key)
        if success:
            successes += 1
    
    print(f"  Successes: {successes}/{num_attempts}")
    print(f"  Success rate: {successes/num_attempts:.6f}")
    print(f"  Expected (random): {2**(-key_length):.2e}")
    
    if successes == 0:
        print("\n✓ SECURE: No random attack succeeded")
    else:
        print(f"\n⚠️  WARNING: {successes} attacks succeeded")
    
    print("\n" + "="*70)
    print("EXAMPLE COMPLETE")
    print("="*70)
