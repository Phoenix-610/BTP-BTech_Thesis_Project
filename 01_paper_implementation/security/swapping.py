"""
Swapping Security Scheme
Transforms weight matrix by swapping adjacent columns based on PUF key
"""

import numpy as np

class ColumnSwapping:
    """
    Implements column swapping protection scheme for BNN weights
    """
    def __init__(self, puf_key_manager):
        """
        Args:
            puf_key_manager: PUFKeyManager instance
        """
        self.puf_manager = puf_key_manager
        
    def transform_weights_and_bn(self, weights, bn_thresholds, layer_id):
        """
        Transform weight matrix and BN thresholds using column swapping
        
        According to equations (9) and (10):
        - If R_k = 1: swap columns k and k+1
        - If R_k = 0: keep columns k and k+1 unchanged
        
        Args:
            weights: Original weight matrix (rows x cols)
            bn_thresholds: BN threshold values (length = cols)
            layer_id: Layer identifier
            
        Returns:
            transformed_weights, transformed_bn, key
        """
        rows, cols = weights.shape
        
        # Generate PUF key (half the number of columns for pair-wise swapping)
        key_length = cols
        key = self.puf_manager.generate_layer_key(layer_id, key_length, 
                                                   method='swapping')
        
        # Transform weights and BN
        transformed_weights = weights.copy()
        transformed_bn = bn_thresholds.copy()
        
        # Process column pairs
        for k in range(0, cols - 1, 2):  # Process pairs (0,1), (2,3), etc.
            key_idx = k // 2
            if key_idx < len(key) and key[key_idx] == 1:
                # Swap columns k and k+1
                # Swap weight columns
                transformed_weights[:, k] = weights[:, k+1].copy()
                transformed_weights[:, k+1] = weights[:, k].copy()
                
                # Swap BN thresholds
                transformed_bn[k] = bn_thresholds[k+1]
                transformed_bn[k+1] = bn_thresholds[k]
                
        return transformed_weights, transformed_bn, key
    
    def transform_output(self, output_vector, key):
        """
        Swap output during inference to recover correct order
        
        Args:
            output_vector: Binary output from comparator
            key: PUF response
            
        Returns:
            recovered_output: Output with swaps reversed
        """
        cols = len(output_vector)
        recovered_output = output_vector.copy()
        
        # Reverse the swaps
        for k in range(0, cols - 1, 2):
            key_idx = k // 2
            if key_idx < len(key) and key[key_idx] == 1:
                # Swap back outputs k and k+1
                recovered_output[k] = output_vector[k+1]
                recovered_output[k+1] = output_vector[k]
                
        return recovered_output
    
    def recover_weights_and_bn(self, transformed_weights, transformed_bn, key):
        """
        Recover original weights and BN thresholds (for testing)
        
        Args:
            transformed_weights: Protected weight matrix
            transformed_bn: Protected BN thresholds
            key: PUF response
            
        Returns:
            Original weights and BN thresholds
        """
        rows, cols = transformed_weights.shape
        recovered_weights = transformed_weights.copy()
        recovered_bn = transformed_bn.copy()
        
        # Reverse the swaps (swapping is its own inverse)
        for k in range(0, cols - 1, 2):
            key_idx = k // 2
            if key_idx < len(key) and key[key_idx] == 1:
                # Swap back columns k and k+1
                recovered_weights[:, k] = transformed_weights[:, k+1].copy()
                recovered_weights[:, k+1] = transformed_weights[:, k].copy()
                
                recovered_bn[k] = transformed_bn[k+1]
                recovered_bn[k+1] = transformed_bn[k]
                
        return recovered_weights, recovered_bn


class RowSwapping:
    """
    Implements row swapping protection scheme for BNN weights
    Similar to column swapping but operates on rows
    """
    def __init__(self, puf_key_manager):
        """
        Args:
            puf_key_manager: PUFKeyManager instance
        """
        self.puf_manager = puf_key_manager
        
    def transform_weights(self, weights, layer_id):
        """
        Transform weight matrix using row swapping
        
        Args:
            weights: Original weight matrix (rows x cols)
            layer_id: Layer identifier
            
        Returns:
            transformed_weights, key
        """
        rows, cols = weights.shape
        
        # Generate PUF key (half the number of rows for pair-wise swapping)
        key_length = rows
        key = self.puf_manager.generate_layer_key(layer_id, key_length, 
                                                   method='row_swapping')
        
        # Transform weights
        transformed_weights = weights.copy()
        
        # Process row pairs
        for j in range(0, rows - 1, 2):  # Process pairs (0,1), (2,3), etc.
            key_idx = j // 2
            if key_idx < len(key) and key[key_idx] == 1:
                # Swap rows j and j+1
                transformed_weights[j, :] = weights[j+1, :].copy()
                transformed_weights[j+1, :] = weights[j, :].copy()
                
        return transformed_weights, key
    
    def transform_input(self, input_vector, key):
        """
        Swap input elements during inference
        
        Args:
            input_vector: Binary input vector
            key: PUF response
            
        Returns:
            transformed_input: Input with swaps applied
        """
        rows = len(input_vector)
        transformed_input = input_vector.copy()
        
        for j in range(0, rows - 1, 2):
            key_idx = j // 2
            if key_idx < len(key) and key[key_idx] == 1:
                # Swap inputs j and j+1
                transformed_input[j] = input_vector[j+1]
                transformed_input[j+1] = input_vector[j]
                
        return transformed_input
    
    def recover_weights(self, transformed_weights, key):
        """
        Recover original weights (for testing)
        
        Args:
            transformed_weights: Protected weight matrix
            key: PUF response
            
        Returns:
            Original weight matrix
        """
        rows, cols = transformed_weights.shape
        recovered_weights = transformed_weights.copy()
        
        # Reverse the swaps
        for j in range(0, rows - 1, 2):
            key_idx = j // 2
            if key_idx < len(key) and key[key_idx] == 1:
                recovered_weights[j, :] = transformed_weights[j+1, :].copy()
                recovered_weights[j+1, :] = transformed_weights[j, :].copy()
                
        return recovered_weights
