"""
Error Correction for PUF Keys

Implements three approaches:
1. Repetition Code (simple, high redundancy)
2. Threshold-Based Tolerance (detect when to remap)
3. Adaptive (combination)
"""

import numpy as np


class RepetitionCode:
    """
    Simple repetition code: each bit is repeated N times.
    Decoding: majority vote.
    """
    
    def __init__(self, repetitions=3):
        assert repetitions % 2 == 1, "Repetitions must be odd for majority vote"
        self.repetitions = repetitions
        self.max_correctable = (repetitions - 1) // 2
    
    def encode(self, key):
        """Encode key by repeating each bit."""
        return np.repeat(key, self.repetitions)
    
    def decode(self, noisy_encoded_key):
        """Decode by taking majority vote in each block."""
        blocks = noisy_encoded_key.reshape(-1, self.repetitions)
        decoded = (blocks.sum(axis=1) > self.repetitions / 2).astype(np.int32)
        return decoded


class ThresholdErrorCorrection:
    """
    Threshold-based error correction with per-layer golden keys.
    """
    
    def __init__(self, tolerance_threshold=0.05):
        self.tolerance_threshold = tolerance_threshold
        self.golden_keys = {}  # FIXED: dict of golden keys per layer
    
    def enroll(self, layer_id, key):
        """Store golden reference key for a specific layer."""
        self.golden_keys[layer_id] = key.copy()
    
    def check_and_correct(self, layer_id, noisy_key):
        """
        Check if BER is within tolerance for a specific layer.
        
        Returns:
            corrected_key, ber, needs_remap
        """
        if layer_id not in self.golden_keys:
            raise ValueError(f"Must call enroll() for layer {layer_id} first")
        
        golden = self.golden_keys[layer_id]
        ber = np.mean(golden != noisy_key)
        
        if ber <= self.tolerance_threshold:
            return golden.copy(), ber, False
        else:
            return None, ber, True


class AdaptiveKeyManager:
    """
    Adaptive key management with error correction.
    """
    
    def __init__(self, error_correction='repetition', 
                 repetitions=3, tolerance_threshold=0.05):
        self.error_correction = error_correction
        
        if error_correction == 'repetition':
            self.ecc = RepetitionCode(repetitions)
        elif error_correction == 'threshold':
            self.ecc = ThresholdErrorCorrection(tolerance_threshold)
        elif error_correction == 'none':
            self.ecc = None
        else:
            raise ValueError(f"Unknown error correction: {error_correction}")
        
        self.golden_keys = {}
        self.helper_data = {}
    
    def enroll(self, layer_id, key):
        """Enrollment phase: store golden key and helper data."""
        self.golden_keys[layer_id] = key.copy()
        
        if self.error_correction == 'repetition':
            self.helper_data[layer_id] = self.ecc.encode(key)
        elif self.error_correction == 'threshold':
            self.ecc.enroll(layer_id, key)  # FIXED: pass layer_id
    
    def reconstruct(self, layer_id, noisy_key):
        """
        Reconstruction phase: correct noisy key using helper data.
        
        Returns:
            corrected_key, ber, needs_remap
        """
        golden = self.golden_keys[layer_id]
        ber = np.mean(golden != noisy_key)
        
        if self.error_correction == 'none':
            return noisy_key.copy(), ber, False
        
        elif self.error_correction == 'repetition':
            noisy_encoded = self.ecc.encode(noisy_key)
            corrected = self.ecc.decode(noisy_encoded)
            corrected_ber = np.mean(golden != corrected)
            
            if corrected_ber == 0:
                return corrected, ber, False
            else:
                return None, ber, True
        
        elif self.error_correction == 'threshold':
            return self.ecc.check_and_correct(layer_id, noisy_key)  # FIXED
    
    def trigger_remapping(self, layer_id, new_key):
        """Trigger remapping: update golden key and helper data."""
        self.enroll(layer_id, new_key)
        return True
    
    
def analyze_error_correction_performance(base_ber_range, key_length=100, 
                                        repetitions=3, num_trials=100):
    """
    Analyze error correction performance across different BER levels.
    
    Returns:
        dict: {
            'no_correction': {ber: residual_ber_after_correction},
            'repetition_3': {...},
            'repetition_5': {...},
            'threshold_5pct': {...},
        }
    """
    results = {
        'no_correction': {},
        f'repetition_{repetitions}': {},
        'threshold_5pct': {},
    }
    
    for base_ber in base_ber_range:
        residuals_none = []
        residuals_rep = []
        residuals_thresh = []
        
        for trial in range(num_trials):
            # Generate golden key
            rng = np.random.RandomState(trial)
            golden_key = rng.randint(0, 2, key_length)
            
            # Generate noisy key with target BER
            num_errors = int(base_ber * key_length)
            noisy_key = golden_key.copy()
            if num_errors > 0:
                error_positions = rng.choice(key_length, num_errors, replace=False)
                noisy_key[error_positions] = 1 - noisy_key[error_positions]
            
            # Test 1: No correction
            residual_ber = np.mean(golden_key != noisy_key)
            residuals_none.append(residual_ber)
            
            # Test 2: Repetition code
            rep_ecc = RepetitionCode(repetitions)
            encoded = rep_ecc.encode(golden_key)
            noisy_encoded = rep_ecc.encode(noisy_key)
            corrected = rep_ecc.decode(noisy_encoded)
            residual_ber = np.mean(golden_key != corrected)
            residuals_rep.append(residual_ber)
            
            # Test 3: Threshold (5%)
            thresh_ecc = ThresholdErrorCorrection(tolerance_threshold=0.05)
            thresh_ecc.enroll(golden_key)
            corrected, ber, needs_remap = thresh_ecc.check_and_correct(noisy_key)
            if not needs_remap:
                residual_ber = 0.0  # Within tolerance, use golden
            else:
                residual_ber = ber  # Needs remapping
            residuals_thresh.append(residual_ber)
        
        results['no_correction'][base_ber] = np.mean(residuals_none)
        results[f'repetition_{repetitions}'][base_ber] = np.mean(residuals_rep)
        results['threshold_5pct'][base_ber] = np.mean(residuals_thresh)
    
    return results


if __name__ == '__main__':
    # Quick test
    print("Testing Error Correction Codes\n")
    
    # Test repetition code
    rep = RepetitionCode(repetitions=3)
    key = np.array([1, 0, 1, 1, 0])
    encoded = rep.encode(key)
    print(f"Original key:  {key}")
    print(f"Encoded (rep3): {encoded}")
    
    # Inject errors
    noisy = encoded.copy()
    noisy[1] = 1 - noisy[1]  # Flip 1 bit in first block
    noisy[8] = 1 - noisy[8]  # Flip 1 bit in third block
    print(f"Noisy encoded:  {noisy}")
    
    decoded = rep.decode(noisy)
    print(f"Decoded:        {decoded}")
    print(f"Match original: {np.array_equal(key, decoded)}\n")
    
    # Test threshold correction
    thresh = ThresholdErrorCorrection(tolerance_threshold=0.1)
    golden = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0])
    thresh.enroll(golden)
    
    # Case 1: Small BER (5%)
    noisy = golden.copy()
    noisy[0] = 1 - noisy[0]  # 1 error out of 10 = 10% BER
    corrected, ber, needs_remap = thresh.check_and_correct(noisy)
    print(f"Case 1: BER={ber:.1%}, Needs remap: {needs_remap}")
    
    # Case 2: Large BER (20%)
    noisy[1] = 1 - noisy[1]
    noisy[2] = 1 - noisy[2]  # 3 errors out of 10 = 30% BER
    corrected, ber, needs_remap = thresh.check_and_correct(noisy)
    print(f"Case 2: BER={ber:.1%}, Needs remap: {needs_remap}")
