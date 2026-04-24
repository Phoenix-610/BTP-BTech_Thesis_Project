"""
BNN Model with PUF-Based Security (Row/Column Inversion)

This implements the BNN architecture from Rajendran et al. with:
- 3-layer fully connected network (FC1: 784→512, FC2: 512→512, FC3: 512→10)
- Binary weights (+1/-1)
- PUF-based row inversion for security
- Sign activation function
"""

import numpy as np
import pickle


class BinaryNeuralNetwork:
    """
    Binary Neural Network (BNN) with +1/-1 weights.
    
    Architecture:
        FC1: 784 → 512
        FC2: 512 → 512
        FC3: 512 → 10
    """
    
    def __init__(self, seed=42):
        """Initialize BNN with random binary weights."""
        np.random.seed(seed)
        
        # Layer sizes
        self.layer_sizes = {
            'fc1': (512, 784),  # (output, input)
            'fc2': (512, 512),
            'fc3': (10, 512)
        }
        
        # Initialize binary weights (+1 or -1)
        self.weights = {}
        for layer, (out_size, in_size) in self.layer_sizes.items():
            # Random binary weights
            self.weights[layer] = np.random.choice([-1, 1], size=(out_size, in_size))
        
        print(f"[BNN] Initialized with {self.count_parameters()} parameters")
    
    def count_parameters(self):
        """Count total number of parameters."""
        total = 0
        for layer, W in self.weights.items():
            total += W.shape[0] * W.shape[1]
        return total
    
    def sign_activation(self, x):
        """Binary activation: sign(x) = +1 if x >= 0, else -1."""
        return np.where(x >= 0, 1, -1)
    
    def forward(self, x, verbose=False):
        """
        Forward pass through BNN.
        
        Args:
            x: Input vector (784,)
            verbose: Print layer outputs
            
        Returns:
            output: Final layer output (10,)
        """
        # Flatten input if needed
        if len(x.shape) > 1:
            x = x.flatten()
        
        # Normalize to +1/-1
        x = np.where(x >= 0.5, 1, -1)
        
        # FC1
        h1 = self.weights['fc1'] @ x
        a1 = self.sign_activation(h1)
        if verbose:
            print(f"  FC1: ({self.weights['fc1'].shape}) → output shape {a1.shape}")
        
        # FC2
        h2 = self.weights['fc2'] @ a1
        a2 = self.sign_activation(h2)
        if verbose:
            print(f"  FC2: ({self.weights['fc2'].shape}) → output shape {a2.shape}")
        
        # FC3
        h3 = self.weights['fc3'] @ a2
        output = h3  # No activation on final layer
        if verbose:
            print(f"  FC3: ({self.weights['fc3'].shape}) → output shape {output.shape}")
        
        return output
    
    def predict(self, x):
        """Predict class for single input."""
        output = self.forward(x)
        return np.argmax(output)
    
    def evaluate(self, X, y, verbose=False):
        """
        Evaluate accuracy on dataset.
        
        Args:
            X: Input data (N, 784)
            y: Labels (N,)
            verbose: Print progress
            
        Returns:
            accuracy: Classification accuracy
        """
        correct = 0
        total = len(y)
        
        for i in range(total):
            pred = self.predict(X[i])
            if pred == y[i]:
                correct += 1
            
            if verbose and (i + 1) % 1000 == 0:
                print(f"  Evaluated {i+1}/{total} samples...")
        
        accuracy = correct / total
        return accuracy
    
    def apply_puf_transformation(self, puf_keys):
        """
        Apply PUF-based row inversion to weights.
        
        Args:
            puf_keys: Dict of PUF keys for each layer
                     {'fc1': key1, 'fc2': key2, 'fc3': key3}
        
        Returns:
            transformed_weights: Transformed weight matrices
        """
        transformed = {}
        
        for layer in ['fc1', 'fc2', 'fc3']:
            W = self.weights[layer].copy()
            key = puf_keys[layer]
            
            # Row inversion: flip columns where key bit = 1
            for j in range(W.shape[1]):
                if key[j] == 1:
                    W[:, j] = -W[:, j]
            
            transformed[layer] = W
        
        return transformed
    
    def save(self, filepath):
        """Save model weights to file."""
        with open(filepath, 'wb') as f:
            pickle.dump(self.weights, f)
        print(f"[BNN] Model saved to {filepath}")
    
    def load(self, filepath):
        """Load model weights from file."""
        with open(filepath, 'rb') as f:
            self.weights = pickle.load(f)
        print(f"[BNN] Model loaded from {filepath}")


class SecureBNNInference:
    """
    Secure BNN Inference using PUF-based input transformation.
    
    When weights are transformed using PUF key:
        W* = RowInversion(W, key)
    
    To get correct inference:
        x* = ApplyTransformation(x, key)
        y = W* @ x* = W @ x  (transformations cancel)
    """
    
    def __init__(self, bnn_model, transformed_weights):
        """
        Initialize secure inference engine.
        
        Args:
            bnn_model: Original BNN model (for structure)
            transformed_weights: PUF-transformed weights
        """
        self.bnn = bnn_model
        self.transformed_weights = transformed_weights
    
    def apply_input_transformation(self, x, puf_key_fc1):
        """
        Apply PUF transformation to input.
        
        Args:
            x: Input vector (784,)
            puf_key_fc1: PUF key for FC1 (784 bits)
            
        Returns:
            x_transformed: Transformed input
        """
        # Flatten and binarize
        x = x.flatten()
        x = np.where(x >= 0.5, 1, -1)
        
        # Apply transformation: flip elements where key bit = 1
        x_transformed = x.copy()
        for i in range(len(puf_key_fc1)):
            if puf_key_fc1[i] == 1:
                x_transformed[i] = -x_transformed[i]
        
        return x_transformed
    
    def forward_secure(self, x, puf_keys):
        """
        Secure forward pass with transformed weights.
        
        Args:
            x: Input (784,)
            puf_keys: Dict of PUF keys
            
        Returns:
            output: Prediction (10,)
        """
        # Transform input using FC1 key
        x_transformed = self.apply_input_transformation(x, puf_keys['fc1'])
        
        # FC1 with transformed weights and input
        h1 = self.transformed_weights['fc1'] @ x_transformed
        a1 = np.where(h1 >= 0, 1, -1)
        
        # FC2 - need to transform activation using FC2 key
        a1_transformed = a1.copy()
        for i in range(len(puf_keys['fc2'])):
            if puf_keys['fc2'][i] == 1:
                a1_transformed[i] = -a1_transformed[i]
        
        h2 = self.transformed_weights['fc2'] @ a1_transformed
        a2 = np.where(h2 >= 0, 1, -1)
        
        # FC3 - transform activation using FC3 key
        a2_transformed = a2.copy()
        for i in range(len(puf_keys['fc3'])):
            if puf_keys['fc3'][i] == 1:
                a2_transformed[i] = -a2_transformed[i]
        
        h3 = self.transformed_weights['fc3'] @ a2_transformed
        
        return h3
    
    def predict_secure(self, x, puf_keys):
        """Secure prediction with PUF keys."""
        output = self.forward_secure(x, puf_keys)
        return np.argmax(output)
    
    def evaluate_secure(self, X, y, puf_keys, verbose=False):
        """Evaluate accuracy with secure inference."""
        correct = 0
        total = len(y)
        
        for i in range(total):
            pred = self.predict_secure(X[i], puf_keys)
            if pred == y[i]:
                correct += 1
            
            if verbose and (i + 1) % 1000 == 0:
                print(f"  Evaluated {i+1}/{total} samples...")
        
        accuracy = correct / total
        return accuracy


def load_mnist_sample(num_samples=1000, seed=42):
    """
    Load a sample of MNIST data for testing.
    
    Returns:
        X_train, y_train, X_test, y_test
    """
    np.random.seed(seed)
    
    # Generate synthetic MNIST-like data for testing
    # In real implementation, load from keras.datasets.mnist
    print(f"[DATA] Generating {num_samples} synthetic MNIST samples...")
    
    X_train = np.random.rand(num_samples, 784)
    y_train = np.random.randint(0, 10, num_samples)
    
    X_test = np.random.rand(num_samples // 5, 784)
    y_test = np.random.randint(0, 10, num_samples // 5)
    
    print(f"[DATA] Train: {X_train.shape}, Test: {X_test.shape}")
    
    return X_train, y_train, X_test, y_test


if __name__ == '__main__':
    print("="*70)
    print("BNN MODEL WITH PUF-BASED SECURITY - DEMO")
    print("="*70)
    
    # Create BNN
    print("\n1. Creating BNN model...")
    bnn = BinaryNeuralNetwork(seed=42)
    
    # Load data
    print("\n2. Loading MNIST data...")
    X_train, y_train, X_test, y_test = load_mnist_sample(1000)
    
    # Test normal inference
    print("\n3. Testing normal inference...")
    acc_normal = bnn.evaluate(X_test[:100], y_test[:100])
    print(f"   Normal accuracy: {acc_normal:.2%}")
    
    # Generate PUF keys
    print("\n4. Generating PUF keys...")
    puf_keys = {
        'fc1': np.random.randint(0, 2, 784),
        'fc2': np.random.randint(0, 2, 512),
        'fc3': np.random.randint(0, 2, 512)
    }
    print(f"   FC1 key: {len(puf_keys['fc1'])} bits")
    print(f"   FC2 key: {len(puf_keys['fc2'])} bits")
    print(f"   FC3 key: {len(puf_keys['fc3'])} bits")
    
    # Transform weights
    print("\n5. Applying PUF transformation to weights...")
    transformed_weights = bnn.apply_puf_transformation(puf_keys)
    
    # Secure inference
    print("\n6. Testing secure inference...")
    secure_engine = SecureBNNInference(bnn, transformed_weights)
    acc_secure = secure_engine.evaluate_secure(X_test[:100], y_test[:100], puf_keys)
    print(f"   Secure accuracy: {acc_secure:.2%}")
    
    # Test without key (attacker)
    print("\n7. Testing attacker (random key)...")
    random_keys = {
        'fc1': np.random.randint(0, 2, 784),
        'fc2': np.random.randint(0, 2, 512),
        'fc3': np.random.randint(0, 2, 512)
    }
    acc_attacker = secure_engine.evaluate_secure(X_test[:100], y_test[:100], random_keys)
    print(f"   Attacker accuracy: {acc_attacker:.2%} (should be ~10% for 10 classes)")
    
    print("\n" + "="*70)
    print("RESULTS:")
    print(f"  Normal inference: {acc_normal:.2%}")
    print(f"  Secure inference (with key): {acc_secure:.2%}")
    print(f"  Attacker (random key): {acc_attacker:.2%}")
    print("="*70)
