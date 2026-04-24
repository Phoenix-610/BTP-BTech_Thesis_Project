"""
Memristor Crossbar Simulation Module
Simulates RRAM-based crossbar arrays for BNN implementation
"""

import numpy as np
import torch
import torch.nn as nn

class MemristorDevice:
    """
    Simulates a single memristor device with two resistance states
    LRS (Low Resistance State) and HRS (High Resistance State)
    """
    def __init__(self, R_LRS=1e3, R_HRS=1e5, variability=0.1):
        """
        Args:
            R_LRS: Low resistance state (Ohms)
            R_HRS: High resistance state (Ohms)  
            variability: Device-to-device variability (0-1)
        """
        self.R_LRS = R_LRS
        self.R_HRS = R_HRS
        self.variability = variability
        self.state = None  # Will be 'LRS' or 'HRS'
        self.resistance = None
        
    def program(self, state):
        """Program memristor to LRS or HRS"""
        if state not in ['LRS', 'HRS']:
            raise ValueError("State must be 'LRS' or 'HRS'")
        
        self.state = state
        
        # Add variability to resistance
        if state == 'LRS':
            base_R = self.R_LRS
        else:
            base_R = self.R_HRS
            
        # Add gaussian noise for variability
        noise = np.random.normal(0, self.variability * base_R)
        self.resistance = base_R + noise
        
        return self.resistance
    
    def read(self):
        """Read current resistance value"""
        return self.resistance
    
    def get_conductance(self):
        """Return conductance (1/R)"""
        return 1.0 / self.resistance if self.resistance > 0 else 0


class MemristorCrossbar:
    """
    Simulates a memristor crossbar array for BNN
    Uses 2 memristors per weight (differential pair)
    """
    def __init__(self, rows, cols, variability=0.1):
        """
        Args:
            rows: Number of rows (input features)
            cols: Number of columns (output features)
            variability: Device variability
        """
        self.rows = rows
        self.cols = cols
        self.variability = variability
        
        # Create 2D array of memristor pairs
        # Each weight needs 2 memristors (positive and negative)
        self.memristors_pos = [[MemristorDevice(variability=variability) 
                               for _ in range(cols)] for _ in range(rows)]
        self.memristors_neg = [[MemristorDevice(variability=variability) 
                               for _ in range(cols)] for _ in range(rows)]
        
        # Store the logical weight values
        self.weights = None
        
    def program_weights(self, weight_matrix):
        """
        Program the crossbar with binary weights (+1 or -1)
        
        Mapping:
        +1 -> Top cell: LRS, Bottom cell: HRS  -> (1, 0)
        -1 -> Top cell: HRS, Bottom cell: LRS  -> (0, 1)
        
        Args:
            weight_matrix: 2D array of binary weights (+1 or -1)
        """
        if weight_matrix.shape != (self.rows, self.cols):
            raise ValueError(f"Weight matrix shape {weight_matrix.shape} doesn't match crossbar ({self.rows}, {self.cols})")
        
        self.weights = weight_matrix.copy()
        
        for i in range(self.rows):
            for j in range(self.cols):
                if weight_matrix[i, j] == 1:
                    # +1: positive cell -> LRS, negative cell -> HRS
                    self.memristors_pos[i][j].program('LRS')
                    self.memristors_neg[i][j].program('HRS')
                elif weight_matrix[i, j] == -1:
                    # -1: positive cell -> HRS, negative cell -> LRS
                    self.memristors_pos[i][j].program('HRS')
                    self.memristors_neg[i][j].program('LRS')
                else:
                    raise ValueError(f"Weight must be +1 or -1, got {weight_matrix[i, j]}")
    
    def matrix_vector_multiply(self, input_vector):
        """
        Perform analog MVM operation in crossbar
        
        Args:
            input_vector: Binary input vector (+1 or -1)
            
        Returns:
            output: Result of MVM operation
        """
        if len(input_vector) != self.rows:
            raise ValueError(f"Input vector length {len(input_vector)} doesn't match rows {self.rows}")
        
        # Convert binary input to voltage levels
        # +1 -> V_READ, -1 -> 0
        V_READ = 0.2  # 200mV read voltage
        voltages = np.array([V_READ if x == 1 else 0 for x in input_vector])
        
        # Calculate currents through each column
        output_currents = np.zeros(self.cols)
        
        for j in range(self.cols):
            # Current through positive cells
            I_pos = sum(voltages[i] * self.memristors_pos[i][j].get_conductance() 
                       for i in range(self.rows))
            
            # Current through negative cells  
            I_neg = sum(voltages[i] * self.memristors_neg[i][j].get_conductance() 
                       for i in range(self.rows))
            
            # Differential current
            output_currents[j] = I_pos - I_neg
        
        return output_currents
    
    def read_weights(self):
        """
        Read back weights from memristor states (simulates physical attack)
        
        Returns:
            Recovered weight matrix
        """
        recovered_weights = np.zeros((self.rows, self.cols))
        
        for i in range(self.rows):
            for j in range(self.cols):
                # Read conductance states
                G_pos = self.memristors_pos[i][j].get_conductance()
                G_neg = self.memristors_neg[i][j].get_conductance()
                
                # Decode based on differential conductance
                if G_pos > G_neg:
                    recovered_weights[i, j] = 1
                else:
                    recovered_weights[i, j] = -1
                    
        return recovered_weights
    
    def get_crossbar_state(self):
        """Get detailed state for visualization"""
        state = {
            'shape': (self.rows, self.cols),
            'weights': self.weights.copy() if self.weights is not None else None,
            'resistances_pos': np.array([[self.memristors_pos[i][j].resistance 
                                         for j in range(self.cols)] 
                                        for i in range(self.rows)]),
            'resistances_neg': np.array([[self.memristors_neg[i][j].resistance 
                                         for j in range(self.cols)] 
                                        for i in range(self.rows)]),
        }
        return state


class BNNLayer:
    """
    BNN layer with batch normalization integrated into crossbar
    """
    def __init__(self, input_size, output_size, BN_params=None, 
                 bn_architecture='single_column', variability=0.1):
        """
        Args:
            input_size: Number of input features
            output_size: Number of output features
            BN_params: Dict with batch norm parameters {beta, sigma, epsilon, gamma, mu}
            bn_architecture: 'single_column' or 'double_column'
            variability: Memristor variability
        """
        self.input_size = input_size
        self.output_size = output_size
        self.bn_architecture = bn_architecture
        
        # Create memristor crossbar
        self.crossbar = MemristorCrossbar(input_size, output_size, variability)
        
        # Batch normalization thresholds
        if BN_params is not None:
            self.compute_bn_thresholds(BN_params)
        else:
            # Default: no BN, threshold = 0
            self.B_k = np.zeros(output_size)
    
    def compute_bn_thresholds(self, BN_params):
        """
        Compute BN thresholds according to equation (1) in paper
        B_k = -beta / sqrt(sigma^2 + epsilon) * gamma + mu
        """
        beta = BN_params['beta']
        sigma = BN_params['sigma']
        epsilon = BN_params['epsilon']
        gamma = BN_params['gamma']
        mu = BN_params['mu']
        
        self.B_k = -beta / np.sqrt(sigma**2 + epsilon) * gamma + mu
        
        # For crossbar implementation, modify to 2*B_k/2 for even number property
        self.B_k = 2 * (self.B_k / 2)
    
    def forward(self, input_vector):
        """
        Forward pass through BNN layer
        
        Args:
            input_vector: Binary input (+1/-1)
            
        Returns:
            Binary output (+1/-1)
        """
        # MVM in crossbar
        y_k = self.crossbar.matrix_vector_multiply(input_vector)
        
        # Apply activation with BN threshold
        output = np.where(y_k < self.B_k, -1, 1)
        
        return output
    
    def program_weights(self, weights):
        """Program layer weights into crossbar"""
        self.crossbar.program_weights(weights)
