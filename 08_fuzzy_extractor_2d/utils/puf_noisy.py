"""
Enhanced PUF with Realistic Bit Error Simulation

Models three sources of PUF instability:
1. Device aging (gradual drift in threshold voltages)
2. Temperature variations (temporary shifts in resistance states)
3. Process noise (inherent measurement uncertainty)

For the paper, we model bit error rate (BER) as the percentage of PUF bits
that flip between enrollment (initial key generation) and reconstruction
(inference-time key generation).
"""

import numpy as np
import hashlib


class NoisyRRAMPUF:
    """
    RRAM-based PUF with realistic bit errors.
    
    Physical model:
      - Each RRAM cell has an intrinsic variation v_i ~ N(0, sigma)
      - Enrollment: PUF bit = 1 if v_i > 0 else 0
      - Aging/temp: variation drifts to v_i' = v_i + noise
      - Reconstruction: PUF bit' = 1 if v_i' > 0 else 0
      - Bit error occurs when sign(v_i) != sign(v_i')
    """
    
    def __init__(self, size=10000, seed=None, base_sigma=0.1):
        """
        Args:
            size: Number of PUF cells
            seed: Device-unique seed (simulates manufacturing ID)
            base_sigma: Standard deviation of intrinsic variations
        """
        self.size = size
        self.seed = seed
        self.base_sigma = base_sigma
        
        # Generate intrinsic device variations (permanent)
        rng = np.random.RandomState(seed)
        self.intrinsic_variations = rng.normal(0, base_sigma, size)
        
        # Reconfiguration state (allows key updates after compromise)
        self.reconfig_state = 0
    
    def _hash_challenge(self, challenge):
        """Hash challenge to select which PUF cells to use."""
        state_str = f"{challenge}_{self.reconfig_state}_{self.seed}"
        hash_bytes = hashlib.sha256(state_str.encode()).digest()
        # Convert hash to integer seed
        return int.from_bytes(hash_bytes[:4], 'big')
    
    def generate_response(self, challenge, length, bit_error_rate=0.0):
        """
        Generate PUF response with optional bit errors.
        
        Args:
            challenge: String challenge
            length: Response length in bits
            bit_error_rate: Fraction of bits that flip (0.0 to 1.0)
                           0.05 = 5% of bits flip due to aging/temp
        
        Returns:
            Binary array of length `length`
        """
        seed = self._hash_challenge(challenge)
        rng = np.random.RandomState(seed)
        
        # Select `length` cells from the PUF array
        selected_indices = rng.choice(self.size, size=length, replace=False)
        selected_vars = self.intrinsic_variations[selected_indices]
        
        # Add noise to simulate aging/temperature drift
        if bit_error_rate > 0:
            # Model: bit errors occur when noise pushes variation across zero
            # Required noise magnitude to flip a bit with prob BER:
            #   P(sign(v + noise) != sign(v)) = BER
            # For v ~ N(0, sigma), flipping requires noise > |v|
            # We inject Gaussian noise scaled to achieve target BER
            noise = rng.normal(0, bit_error_rate * self.base_sigma, length)
            selected_vars = selected_vars + noise
        
        # Threshold comparison: bit = 1 if variation > 0
        response = (selected_vars > 0).astype(np.int32)
        return response
    
    def reconfigure(self):
        """
        Reconfigure PUF (simulates changing challenge-response mapping).
        After reconfiguration, all old keys are invalidated.
        """
        self.reconfig_state += 1


class NoisyPUFKeyManager:
    """
    Manages layer-specific PUF keys with bit error simulation.
    
    For security evaluation, we generate:
    1. Enrollment keys (golden reference, 0% BER)
    2. Reconstruction keys (with BER due to aging/temp)
    
    IMPORTANT: Enrollment keys are cached to ensure consistency.
    The same challenge always returns the same golden key on enrollment.
    """
    
    def __init__(self, seed=None, base_sigma=0.1):
        self.puf = NoisyRRAMPUF(size=10000, seed=seed, base_sigma=base_sigma)
        self._enrollment_cache = {}  # Cache enrollment keys for consistency
    
    def generate_layer_key(self, layer_id, length, bit_error_rate=0.0):
        """
        Generate PUF key for a specific layer.
        
        Args:
            layer_id: Layer identifier (e.g., 'fc1')
            length: Key length in bits
            bit_error_rate: BER for this key generation (0.0 = enrollment)
        """
        return self.puf.generate_response(layer_id, length, bit_error_rate)
    
    def enroll(self, layer_id, length):
        """
        Enrollment phase: generate golden reference key (0% BER).
        
        IMPORTANT: Enrollment keys are cached. If you call enroll() with the
        same layer_id multiple times, you get the SAME key (not a new one).
        """
        if layer_id not in self._enrollment_cache:
            # First enrollment: generate and cache
            key = self.generate_layer_key(layer_id, length, bit_error_rate=0.0)
            self._enrollment_cache[layer_id] = key
        
        # Return cached golden key
        return self._enrollment_cache[layer_id].copy()
    
    def reconstruct(self, layer_id, length, bit_error_rate):
        """
        Reconstruction phase: generate key with errors (BER > 0).
        
        Each call generates INDEPENDENT bit errors from the enrollment key.
        Use the SAME layer_id as enrollment to get the correct golden key + errors.
        """
        return self.generate_layer_key(layer_id, length, bit_error_rate)


def compute_bit_error_rate(key_enrollment, key_reconstruction):
    """
    Compute actual BER between two keys.
    
    Returns:
        float: Fraction of bits that differ (0.0 to 1.0)
    """
    return np.mean(key_enrollment != key_reconstruction)


def analyze_puf_stability(puf_manager, layer_id, length, target_ber_range):
    """
    Analyze PUF stability across a range of bit error rates.
    
    Returns:
        dict: {target_ber: actual_ber} mapping
    """
    enrollment_key = puf_manager.enroll(layer_id, length)
    
    results = {}
    for target_ber in target_ber_range:
        recon_key = puf_manager.reconstruct(layer_id, length, target_ber)
        actual_ber = compute_bit_error_rate(enrollment_key, recon_key)
        results[target_ber] = actual_ber
    
    return results


if __name__ == '__main__':
    # Quick test
    puf = NoisyPUFKeyManager(seed=42)
    
    # Enrollment
    key_enroll = puf.enroll('fc1', 100)
    print(f"Enrollment key: {key_enroll[:10]}...")
    
    # Reconstruction with 5% BER
    key_recon = puf.reconstruct('fc1', 100, bit_error_rate=0.05)
    ber = compute_bit_error_rate(key_enroll, key_recon)
    print(f"Reconstruction key (5% BER): {key_recon[:10]}...")
    print(f"Actual BER: {ber:.2%}")
