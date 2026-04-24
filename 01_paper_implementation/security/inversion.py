"""
Row Inversion Security Scheme
Transforms weight matrix by inverting rows based on PUF key
"""

import numpy as np

class RowInversion:
    """
    Implements row inversion protection scheme for BNN weights
    """
    def __init__(self, puf_key_manager):
        """
        Args:
            puf_key_manager: PUFKeyManager instance
        """
        self.puf_manager = puf_key_manager
        
    def transform_weights(self, weights, layer_id):
        """
        Transform weight matrix using row inversion
        
        According to equation (3):
        W*_j,k = -W_j,k if R_j = 1, else W_j,k
        
        Args:
            weights: Original weight matrix (rows x cols)
            layer_id: Layer identifier for key generation
            
        Returns:
            transformed_weights: Protected weight matrix
            key: PUF response used for transformation
        """
        rows, cols = weights.shape
        
        # Generate PUF key (one bit per row)
        key = self.puf_manager.generate_layer_key(layer_id, rows, method='row_inversion')
        
        # Transform weights
        transformed_weights = weights.copy()
        for j in range(rows):
            if key[j] == 1:
                # Invert entire row
                transformed_weights[j, :] = -weights[j, :]
                
        return transformed_weights, key
    
    def transform_input(self, input_vector, key):
        """
        Transform input vector during inference
        
        According to equation (4):
        X*_j = -X_j if R_j = 1, else X_j
        
        Args:
            input_vector: Binary input vector
            key: PUF response (one bit per input)
            
        Returns:
            transformed_input: Protected input vector
        """
        transformed_input = input_vector.copy()
        for j in range(len(input_vector)):
            if key[j] == 1:
                # XOR operation (invert if key bit is 1)
                transformed_input[j] = -input_vector[j]
                
        return transformed_input
    
    def recover_weights(self, transformed_weights, key):
        """
        Recover original weights using PUF key (for testing)
        
        Args:
            transformed_weights: Protected weight matrix
            key: PUF response used for transformation
            
        Returns:
            Original weight matrix
        """
        rows, cols = transformed_weights.shape
        recovered_weights = transformed_weights.copy()
        
        for j in range(rows):
            if key[j] == 1:
                recovered_weights[j, :] = -transformed_weights[j, :]
                
        return recovered_weights


class ColumnInversion:
    """
    Implements column inversion protection scheme for BNN weights
    """
    def __init__(self, puf_key_manager):
        """
        Args:
            puf_key_manager: PUFKeyManager instance
        """
        self.puf_manager = puf_key_manager
        
    def transform_weights_and_bn(self, weights, bn_thresholds, layer_id, 
                                   bn_architecture='single_column'):
        """
        Transform weight matrix and BN thresholds using column inversion
        
        According to equations (5), (6), (7):
        - W*_j,k = -W_j,k if R_k = 1, else W_j,k
        - B*_k = -B_k + 2 if R_k = 1 (double-column BN)
        - B*_k = B_k - 2 if R_k = 1 (single-column BN)
        
        Args:
            weights: Original weight matrix (rows x cols)
            bn_thresholds: BN threshold values (length = cols)
            layer_id: Layer identifier
            bn_architecture: 'single_column' or 'double_column'
            
        Returns:
            transformed_weights, transformed_bn, key
        """
        rows, cols = weights.shape
        
        # Generate PUF key (one bit per column)
        key = self.puf_manager.generate_layer_key(layer_id, cols, 
                                                   method='column_inversion')
        
        # Transform weights
        transformed_weights = weights.copy()
        transformed_bn = bn_thresholds.copy()
        
        for k in range(cols):
            if key[k] == 1:
                # Invert entire column
                transformed_weights[:, k] = -weights[:, k]
                
                # Transform BN threshold based on architecture
                if bn_architecture == 'double_column':
                    # Equation (6)
                    transformed_bn[k] = -bn_thresholds[k] + 2
                else:  # single_column
                    # Equation (7)
                    transformed_bn[k] = bn_thresholds[k] - 2
                    
        return transformed_weights, transformed_bn, key
    
    def transform_output(self, output_vector, key):
        """
        Transform output during inference
        
        According to equation (8):
        y_k = -y*_k if R_k = 1, else y*_k
        
        Args:
            output_vector: Binary output from comparator
            key: PUF response (one bit per output)
            
        Returns:
            recovered_output: Correct output after XOR with key
        """
        recovered_output = output_vector.copy()
        for k in range(len(output_vector)):
            if key[k] == 1:
                # XOR operation
                recovered_output[k] = -output_vector[k]
                
        return recovered_output
    
    def recover_weights_and_bn(self, transformed_weights, transformed_bn, 
                                key, bn_architecture='single_column'):
        """
        Recover original weights and BN thresholds (for testing)
        
        Args:
            transformed_weights: Protected weight matrix
            transformed_bn: Protected BN thresholds
            key: PUF response
            bn_architecture: 'single_column' or 'double_column'
            
        Returns:
            Original weights and BN thresholds
        """
        rows, cols = transformed_weights.shape
        recovered_weights = transformed_weights.copy()
        recovered_bn = transformed_bn.copy()
        
        for k in range(cols):
            if key[k] == 1:
                recovered_weights[:, k] = -transformed_weights[:, k]
                
                if bn_architecture == 'double_column':
                    recovered_bn[k] = -(transformed_bn[k] - 2)
                else:
                    recovered_bn[k] = transformed_bn[k] + 2
                    
        return recovered_weights, recovered_bn
