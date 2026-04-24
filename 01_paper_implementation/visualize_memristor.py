"""
Memristor Visualization Script
Creates detailed visualizations of memristor crossbars and BNN layers
"""

import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.memristor import MemristorCrossbar, BNNLayer
from utils.visualization import (visualize_crossbar_state, 
                                 visualize_bnn_architecture,
                                 visualize_memristor_cell_detail)


def visualize_layer_crossbars():
    """
    Visualize memristor crossbar arrays for each BNN layer
    """
    print("Creating memristor crossbar visualizations...")
    
    # Load weights
    if not os.path.exists('models/bnn_weights.npz'):
        print("Error: Trained weights not found!")
        print("Please run: python train_bnn.py first")
        return
    
    weights_data = np.load('models/bnn_weights.npz')
    
    os.makedirs('results/crossbar_visualizations', exist_ok=True)
    
    # Visualize each layer
    for layer_name in ['fc1', 'fc2', 'fc3']:
        print(f"\nVisualizing {layer_name} crossbar...")
        
        weights = weights_data[layer_name]
        print(f"  Shape: {weights.shape}")
        print(f"  +1 weights: {(weights == 1).sum()}")
        print(f"  -1 weights: {(weights == -1).sum()}")
        
        # Create crossbar
        rows, cols = weights.shape[1], weights.shape[0]  # Note: transposed
        crossbar = MemristorCrossbar(rows, cols, variability=0.1)
        
        # Program weights (need to transpose for crossbar orientation)
        crossbar.program_weights(weights.T)
        
        # Visualize full crossbar
        visualize_crossbar_state(
            crossbar,
            title=f'Layer {layer_name.upper()} Memristor Crossbar ({rows}×{cols})',
            save_path=f'results/crossbar_visualizations/{layer_name}_full.png'
        )
        
        # Visualize a smaller section for detail
        small_crossbar = MemristorCrossbar(min(50, rows), min(50, cols), variability=0.1)
        small_crossbar.program_weights(weights.T[:min(50, rows), :min(50, cols)])
        
        visualize_crossbar_state(
            small_crossbar,
            title=f'Layer {layer_name.upper()} Detail (50×50 subset)',
            save_path=f'results/crossbar_visualizations/{layer_name}_detail.png'
        )
    
    print("\nCrossbar visualizations saved to results/crossbar_visualizations/")


def visualize_network_architecture():
    """
    Visualize the complete BNN architecture
    """
    print("\nCreating BNN architecture visualization...")
    
    # Architecture from the paper (Figure 1)
    layer_configs = [
        {'input_size': 784, 'output_size': 512, 'name': 'FC 1'},
        {'input_size': 512, 'output_size': 512, 'name': 'FC 2'},
        {'input_size': 512, 'output_size': 10, 'name': 'FC 3'}
    ]
    
    os.makedirs('results', exist_ok=True)
    
    visualize_bnn_architecture(
        layer_configs,
        save_path='results/bnn_architecture.png'
    )
    
    print("Architecture visualization saved to results/bnn_architecture.png")


def visualize_memristor_details():
    """
    Create detailed visualization of memristor cell structure and operation
    """
    print("\nCreating detailed memristor cell visualization...")
    
    os.makedirs('results', exist_ok=True)
    
    visualize_memristor_cell_detail(
        save_path='results/memristor_cell_details.png'
    )
    
    print("Memristor cell details saved to results/memristor_cell_details.png")


def demonstrate_mvm_operation():
    """
    Demonstrate matrix-vector multiplication in memristor crossbar
    """
    print("\nDemonstrating MVM operation in crossbar...")
    
    # Create a small example crossbar
    rows, cols = 4, 3
    crossbar = MemristorCrossbar(rows, cols)
    
    # Example weights
    weights = np.array([
        [1, -1, 1],
        [-1, 1, -1],
        [1, 1, -1],
        [-1, -1, 1]
    ])
    
    print(f"\nExample weight matrix ({rows}×{cols}):")
    print(weights)
    
    # Program crossbar
    crossbar.program_weights(weights)
    
    # Example input
    input_vector = np.array([1, -1, 1, -1])
    print(f"\nInput vector: {input_vector}")
    
    # Perform MVM
    output = crossbar.matrix_vector_multiply(input_vector)
    
    # Calculate expected output
    expected = weights.T @ input_vector
    
    print(f"\nOutput currents (analog): {output}")
    print(f"Expected output (digital): {expected}")
    print(f"Binarized output: {np.sign(output)}")
    
    # Visualize
    os.makedirs('results/mvm_demo', exist_ok=True)
    
    visualize_crossbar_state(
        crossbar,
        title='Matrix-Vector Multiplication Demo',
        save_path='results/mvm_demo/crossbar_state.png'
    )
    
    print("\nMVM demonstration saved to results/mvm_demo/")


def compare_protected_unprotected():
    """
    Compare protected vs unprotected crossbar states
    """
    print("\nComparing protected vs unprotected crossbars...")
    
    if not os.path.exists('models/bnn_weights.npz'):
        print("Error: Trained weights not found!")
        return
    
    weights_data = np.load('models/bnn_weights.npz')
    original_weights = weights_data['fc1'].T[:50, :50]  # Small subset
    
    # Create unprotected crossbar
    crossbar_original = MemristorCrossbar(50, 50)
    crossbar_original.program_weights(original_weights)
    
    # Create protected crossbar (row inversion example)
    from utils.puf import PUFKeyManager
    from security.inversion import RowInversion
    
    puf_manager = PUFKeyManager(seed=42)
    row_inv = RowInversion(puf_manager)
    
    protected_weights, key = row_inv.transform_weights(original_weights, 'fc1_demo')
    
    crossbar_protected = MemristorCrossbar(50, 50)
    crossbar_protected.program_weights(protected_weights)
    
    os.makedirs('results/protected_comparison', exist_ok=True)
    
    # Visualize both
    visualize_crossbar_state(
        crossbar_original,
        title='Unprotected Crossbar (Attacker can steal weights)',
        save_path='results/protected_comparison/unprotected.png'
    )
    
    visualize_crossbar_state(
        crossbar_protected,
        title='Protected Crossbar (Weights are obfuscated with PUF)',
        save_path='results/protected_comparison/protected.png'
    )
    
    print("\nProtected vs unprotected comparison saved to results/protected_comparison/")


def main():
    """Main visualization function"""
    print("\n" + "="*70)
    print("MEMRISTOR CROSSBAR VISUALIZATIONS")
    print("="*70)
    
    # Check if weights exist
    weights_exist = os.path.exists('models/bnn_weights.npz')
    
    # Always available visualizations
    visualize_network_architecture()
    visualize_memristor_details()
    demonstrate_mvm_operation()
    
    # Weight-dependent visualizations
    if weights_exist:
        visualize_layer_crossbars()
        compare_protected_unprotected()
    else:
        print("\n" + "!"*70)
        print("WARNING: Trained model not found!")
        print("Some visualizations require trained weights.")
        print("Run 'python train_bnn.py' first for complete visualizations.")
        print("!"*70)
    
    print("\n" + "="*70)
    print("VISUALIZATION COMPLETE")
    print("="*70)
    print("\nAll visualizations saved to results/ directory")
    

if __name__ == '__main__':
    main()
