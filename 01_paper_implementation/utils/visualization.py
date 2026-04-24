"""
Visualization Module
Provides visualization tools for memristor crossbars and BNN layers
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
from matplotlib.gridspec import GridSpec

def visualize_crossbar_state(crossbar, title="Memristor Crossbar State", save_path=None):
    """
    Visualize the state of a memristor crossbar array
    
    Args:
        crossbar: MemristorCrossbar instance
        title: Plot title
        save_path: Path to save figure (if None, displays plot)
    """
    state = crossbar.get_crossbar_state()
    weights = state['weights']
    R_pos = state['resistances_pos']
    R_neg = state['resistances_neg']
    
    fig = plt.figure(figsize=(16, 5))
    gs = GridSpec(1, 3, figure=fig)
    
    # Plot 1: Logical weights
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(weights, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    ax1.set_title('Logical Weights\n(+1 = Red, -1 = Blue)')
    ax1.set_xlabel('Output Columns')
    ax1.set_ylabel('Input Rows')
    plt.colorbar(im1, ax=ax1)
    
    # Add grid
    for i in range(weights.shape[0] + 1):
        ax1.axhline(i - 0.5, color='black', linewidth=0.5)
    for j in range(weights.shape[1] + 1):
        ax1.axvline(j - 0.5, color='black', linewidth=0.5)
    
    # Plot 2: Positive cell resistances
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(np.log10(R_pos), cmap='viridis', aspect='auto')
    ax2.set_title('Positive Cells (log₁₀ Resistance)\n(LRS = Low, HRS = High)')
    ax2.set_xlabel('Output Columns')
    ax2.set_ylabel('Input Rows')
    plt.colorbar(im2, ax=ax2, label='log₁₀(R) [Ω]')
    
    # Plot 3: Negative cell resistances
    ax3 = fig.add_subplot(gs[0, 2])
    im3 = ax3.imshow(np.log10(R_neg), cmap='viridis', aspect='auto')
    ax3.set_title('Negative Cells (log₁₀ Resistance)\n(LRS = Low, HRS = High)')
    ax3.set_xlabel('Output Columns')
    ax3.set_ylabel('Input Rows')
    plt.colorbar(im3, ax=ax3, label='log₁₀(R) [Ω]')
    
    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_weight_transformation(original_weights, transformed_weights, 
                                    key, method_name, save_path=None):
    """
    Visualize weight transformation for security schemes
    
    Args:
        original_weights: Original weight matrix
        transformed_weights: Protected weight matrix
        key: PUF key used for transformation
        method_name: Name of protection method
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Original weights
    im0 = axes[0, 0].imshow(original_weights, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    axes[0, 0].set_title('Original Weights')
    axes[0, 0].set_xlabel('Columns')
    axes[0, 0].set_ylabel('Rows')
    plt.colorbar(im0, ax=axes[0, 0])
    
    # Transformed weights
    im1 = axes[0, 1].imshow(transformed_weights, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    axes[0, 1].set_title(f'Transformed Weights ({method_name})')
    axes[0, 1].set_xlabel('Columns')
    axes[0, 1].set_ylabel('Rows')
    plt.colorbar(im1, ax=axes[0, 1])
    
    # Difference (what changed)
    diff = transformed_weights - original_weights
    im2 = axes[1, 0].imshow(diff, cmap='RdBu_r', vmin=-2, vmax=2, aspect='auto')
    axes[1, 0].set_title('Difference (Transformed - Original)')
    axes[1, 0].set_xlabel('Columns')
    axes[1, 0].set_ylabel('Rows')
    plt.colorbar(im2, ax=axes[1, 0])
    
    # PUF key visualization
    if 'row' in method_name.lower():
        key_matrix = np.tile(key.reshape(-1, 1), (1, original_weights.shape[1]))
        axes[1, 1].imshow(key_matrix, cmap='binary', aspect='auto')
        axes[1, 1].set_title('PUF Key (Row-wise)')
    elif 'column' in method_name.lower():
        key_matrix = np.tile(key.reshape(1, -1), (original_weights.shape[0], 1))
        axes[1, 1].imshow(key_matrix, cmap='binary', aspect='auto')
        axes[1, 1].set_title('PUF Key (Column-wise)')
    else:
        axes[1, 1].text(0.5, 0.5, f'Key Length: {len(key)} bits', 
                       ha='center', va='center', fontsize=12)
        axes[1, 1].set_title('PUF Key')
        
    axes[1, 1].set_xlabel('Columns')
    axes[1, 1].set_ylabel('Rows')
    
    fig.suptitle(f'{method_name} Weight Transformation', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved transformation visualization to {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_bnn_architecture(layer_configs, save_path=None):
    """
    Visualize BNN architecture
    
    Args:
        layer_configs: List of dicts with 'input_size', 'output_size', 'name'
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Calculate positions
    num_layers = len(layer_configs)
    layer_width = 0.8 / num_layers
    layer_spacing = 0.1
    
    max_neurons = max(max(cfg['input_size'], cfg['output_size']) 
                     for cfg in layer_configs)
    
    for idx, cfg in enumerate(layer_configs):
        x_pos = idx * (layer_width + layer_spacing)
        
        # Input neurons
        input_height = cfg['input_size'] / max_neurons * 0.8
        input_y = (1 - input_height) / 2
        
        # Draw input layer
        rect_in = Rectangle((x_pos, input_y), layer_width/2, input_height,
                           facecolor='lightblue', edgecolor='black', linewidth=2)
        ax.add_patch(rect_in)
        
        # Output neurons
        output_height = cfg['output_size'] / max_neurons * 0.8
        output_y = (1 - output_height) / 2
        
        # Draw output layer
        rect_out = Rectangle((x_pos + layer_width/2, output_y), layer_width/2, output_height,
                            facecolor='lightcoral', edgecolor='black', linewidth=2)
        ax.add_patch(rect_out)
        
        # Draw connections
        ax.plot([x_pos + layer_width/2, x_pos + layer_width/2], 
               [input_y, input_y + input_height], 'k-', linewidth=1)
        ax.plot([x_pos + layer_width/2, x_pos + layer_width/2],
               [output_y, output_y + output_height], 'k-', linewidth=1)
        
        # Labels
        ax.text(x_pos + layer_width/4, input_y - 0.05, f"{cfg['input_size']}", 
               ha='center', va='top', fontsize=10)
        ax.text(x_pos + 3*layer_width/4, output_y - 0.05, f"{cfg['output_size']}", 
               ha='center', va='top', fontsize=10)
        ax.text(x_pos + layer_width/2, 1.05, cfg['name'], 
               ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax.set_xlim(-0.1, num_layers * (layer_width + layer_spacing))
    ax.set_ylim(-0.2, 1.2)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('BNN Architecture', fontsize=14, fontweight='bold', pad=20)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='lightblue', edgecolor='black', label='Input'),
                      Patch(facecolor='lightcoral', edgecolor='black', label='Output/Hidden')]
    ax.legend(handles=legend_elements, loc='upper right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved architecture visualization to {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_security_results(results_dict, save_path=None):
    """
    Visualize security testing results
    
    Args:
        results_dict: Dict with layer names as keys and accuracy values
        save_path: Path to save figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    layers = list(results_dict.keys())
    accuracies = list(results_dict.values())
    
    # Bar plot
    colors = ['green' if 'None' in layer else 'red' for layer in layers]
    bars = ax1.bar(range(len(layers)), accuracies, color=colors, alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Transformed Layers', fontsize=12)
    ax1.set_ylabel('Inference Accuracy (%)', fontsize=12)
    ax1.set_title('Accuracy vs. Transformed Layers', fontsize=14, fontweight='bold')
    ax1.set_xticks(range(len(layers)))
    ax1.set_xticklabels(layers, rotation=45, ha='right')
    ax1.axhline(y=10, color='gray', linestyle='--', label='Random guess (~10%)')
    ax1.grid(axis='y', alpha=0.3)
    ax1.legend()
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
    
    # Heatmap showing impact
    if len(layers) > 1:
        impact_matrix = np.array([[100 - acc] for acc in accuracies]).T
        im = ax2.imshow(impact_matrix, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=100)
        ax2.set_yticks([0])
        ax2.set_yticklabels(['Security\nImpact'])
        ax2.set_xticks(range(len(layers)))
        ax2.set_xticklabels(layers, rotation=45, ha='right')
        ax2.set_title('Security Impact Heatmap', fontsize=14, fontweight='bold')
        
        # Add text annotations
        for i, acc in enumerate(accuracies):
            impact = 100 - acc
            ax2.text(i, 0, f'{impact:.1f}%', ha='center', va='center', 
                    color='white' if impact > 50 else 'black', fontsize=10)
        
        plt.colorbar(im, ax=ax2, label='Accuracy Drop (%)')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved security results to {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_memristor_cell_detail(save_path=None):
    """
    Detailed visualization of memristor cell structure and operation
    """
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
    
    # 1. Memristor cell structure for +1 weight
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.text(0.5, 0.9, 'Weight = +1', ha='center', fontsize=12, fontweight='bold')
    ax1.add_patch(Rectangle((0.3, 0.5), 0.4, 0.15, facecolor='lightgreen', 
                            edgecolor='black', linewidth=2))
    ax1.text(0.5, 0.575, 'LRS (Low R)', ha='center', va='center', fontsize=10)
    ax1.text(0.2, 0.575, 'Positive', ha='right', fontsize=9)
    
    ax1.add_patch(Rectangle((0.3, 0.2), 0.4, 0.15, facecolor='salmon', 
                            edgecolor='black', linewidth=2))
    ax1.text(0.5, 0.275, 'HRS (High R)', ha='center', va='center', fontsize=10)
    ax1.text(0.2, 0.275, 'Negative', ha='right', fontsize=9)
    
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis('off')
    ax1.set_title('Differential Pair for +1', fontweight='bold')
    
    # 2. Memristor cell structure for -1 weight
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.text(0.5, 0.9, 'Weight = -1', ha='center', fontsize=12, fontweight='bold')
    ax2.add_patch(Rectangle((0.3, 0.5), 0.4, 0.15, facecolor='salmon', 
                            edgecolor='black', linewidth=2))
    ax2.text(0.5, 0.575, 'HRS (High R)', ha='center', va='center', fontsize=10)
    ax2.text(0.2, 0.575, 'Positive', ha='right', fontsize=9)
    
    ax2.add_patch(Rectangle((0.3, 0.2), 0.4, 0.15, facecolor='lightgreen', 
                            edgecolor='black', linewidth=2))
    ax2.text(0.5, 0.275, 'LRS (Low R)', ha='center', va='center', fontsize=10)
    ax2.text(0.2, 0.275, 'Negative', ha='right', fontsize=9)
    
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis('off')
    ax2.set_title('Differential Pair for -1', fontweight='bold')
    
    # 3. Current flow diagram
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.text(0.5, 0.95, 'Current Flow (MVM)', ha='center', fontsize=12, fontweight='bold')
    
    # Draw simple circuit
    ax3.plot([0.2, 0.8], [0.7, 0.7], 'k-', linewidth=2)  # Input line
    ax3.plot([0.3, 0.3], [0.7, 0.3], 'b-', linewidth=2, label='I_pos')
    ax3.plot([0.7, 0.7], [0.7, 0.3], 'r-', linewidth=2, label='I_neg')
    ax3.arrow(0.5, 0.3, 0, -0.1, head_width=0.05, head_length=0.05, fc='green', ec='green')
    ax3.text(0.5, 0.1, 'I_out = I_pos - I_neg', ha='center', fontsize=10, fontweight='bold')
    
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.axis('off')
    ax3.legend(loc='upper right')
    
    # 4. Resistance distribution
    ax4 = fig.add_subplot(gs[1, :])
    
    # Simulate resistance distributions
    np.random.seed(42)
    R_LRS = np.random.normal(1e3, 100, 1000)
    R_HRS = np.random.normal(1e5, 1e4, 1000)
    
    ax4.hist(R_LRS, bins=50, alpha=0.7, label='LRS Distribution', color='lightgreen', edgecolor='black')
    ax4.hist(R_HRS, bins=50, alpha=0.7, label='HRS Distribution', color='salmon', edgecolor='black')
    ax4.set_xlabel('Resistance (Ω)', fontsize=12)
    ax4.set_ylabel('Frequency', fontsize=12)
    ax4.set_title('Memristor Resistance States with Variability', fontsize=14, fontweight='bold')
    ax4.set_xscale('log')
    ax4.legend(fontsize=11)
    ax4.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved memristor detail to {save_path}")
    else:
        plt.show()
    
    plt.close()
