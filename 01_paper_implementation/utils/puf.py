"""
Physical Unclonable Function (PUF) Module
Implements RRAM-based PUF for key generation
"""

import numpy as np
import hashlib

class RRAMBasedPUF:
    """
    Simulates an RRAM-based Physical Unclonable Function
    Based on manufacturing variations in memristor devices
    """
    def __init__(self, puf_size=1024, seed=None):
        """
        Args:
            puf_size: Number of memristor cells in PUF array
            seed: Random seed for reproducibility (simulates device identity)
        """
        self.puf_size = puf_size
        self.seed = seed
        
        # Create PUF cells with manufacturing variations
        # Each cell has slightly different switching characteristics
        if seed is not None:
            np.random.seed(seed)
        
        # Simulate intrinsic device variations (never changes for a device)
        self.intrinsic_variations = np.random.normal(0, 0.1, puf_size)
        
        # Reconfiguration state (can be changed to invalidate old keys)
        self.reconfiguration_state = 0
        
    def generate_response(self, challenge, response_length):
        """
        Generate PUF response for given challenge
        
        Args:
            challenge: Input challenge (can be any hashable data)
            response_length: Desired length of response in bits
            
        Returns:
            Binary response array
        """
        # Hash the challenge with reconfiguration state
        challenge_str = f"{challenge}_{self.reconfiguration_state}"
        challenge_hash = hashlib.sha256(challenge_str.encode()).digest()
        
        # Use hash to select PUF cells
        np.random.seed(int.from_bytes(challenge_hash[:4], 'big'))
        selected_cells = np.random.choice(self.puf_size, response_length, replace=True)
        
        # Generate response based on intrinsic variations
        response = np.zeros(response_length, dtype=int)
        for i, cell_idx in enumerate(selected_cells):
            # Threshold comparison with small noise
            value = self.intrinsic_variations[cell_idx] + np.random.normal(0, 0.01)
            response[i] = 1 if value > 0 else 0
            
        return response
    
    def reconfigure(self):
        """
        Reconfigure PUF (changes response for same challenge)
        This simulates PUF reconfiguration after key compromise
        """
        self.reconfiguration_state += 1
        print(f"PUF reconfigured to state {self.reconfiguration_state}")
        
    def get_state(self):
        """Get current PUF state for debugging"""
        return {
            'size': self.puf_size,
            'reconfiguration_state': self.reconfiguration_state,
            'seed': self.seed
        }


class PUFKeyManager:
    """
    Manages PUF-based key generation for BNN layer protection
    """
    def __init__(self, puf_device=None, seed=None):
        """
        Args:
            puf_device: Existing PUF device (if None, creates new one)
            seed: Random seed for PUF
        """
        if puf_device is None:
            self.puf = RRAMBasedPUF(seed=seed)
        else:
            self.puf = puf_device
            
        # Store generated keys for each layer
        self.layer_keys = {}
        
    def generate_layer_key(self, layer_id, key_length, method='row_inversion'):
        """
        Generate protection key for a specific layer
        
        Args:
            layer_id: Unique identifier for the layer
            key_length: Required key length in bits
            method: Protection method ('row_inversion', 'column_inversion', 'swapping')
            
        Returns:
            Binary key array
        """
        # Create challenge based on layer ID and method
        challenge = f"layer_{layer_id}_{method}"
        
        # Adjust key length for swapping (needs half the size)
        if method == 'swapping':
            actual_length = key_length // 2
        else:
            actual_length = key_length
            
        # Generate response from PUF
        key = self.puf.generate_response(challenge, actual_length)
        
        # Store key
        self.layer_keys[layer_id] = {
            'key': key,
            'length': actual_length,
            'method': method
        }
        
        return key
    
    def get_layer_key(self, layer_id):
        """Retrieve previously generated key for a layer"""
        if layer_id not in self.layer_keys:
            raise ValueError(f"No key generated for layer {layer_id}")
        return self.layer_keys[layer_id]['key']
    
    def reconfigure_puf(self):
        """Reconfigure PUF and clear all layer keys"""
        self.puf.reconfigure()
        self.layer_keys = {}
        print("All layer keys invalidated due to PUF reconfiguration")
        
    def generate_multiple_keys(self, num_keys, key_length):
        """
        Generate multiple different keys (for testing with different PUF responses)
        
        Args:
            num_keys: Number of different keys to generate
            key_length: Length of each key
            
        Returns:
            List of binary key arrays
        """
        keys = []
        for i in range(num_keys):
            challenge = f"test_key_{i}"
            key = self.puf.generate_response(challenge, key_length)
            keys.append(key)
        return keys
