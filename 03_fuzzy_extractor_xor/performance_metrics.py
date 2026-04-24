"""
Performance Metrics Tracker

Tracks:
- Energy consumption (NVM writes vs reads)
- Computational cycles
- Memory operations
- Remapping overhead
"""

import time
import numpy as np


class PerformanceMetrics:
    """
    Track performance metrics for fuzzy extractor operations.
    
    Energy Model (per operation):
    - NVM Read: 10 pJ (pico-joules)
    - NVM Write: 10 nJ (nano-joules) = 1000× read
    - SRAM Read/Write: 1 pJ
    - XOR operation: 0.1 pJ
    - Hash (SHA-256): 100 pJ
    """
    
    # Energy costs (in pico-joules)
    ENERGY_NVM_READ = 10        # 10 pJ per bit
    ENERGY_NVM_WRITE = 10000    # 10 nJ = 10,000 pJ per bit
    ENERGY_SRAM_READ = 1        # 1 pJ per bit
    ENERGY_SRAM_WRITE = 1       # 1 pJ per bit
    ENERGY_XOR = 0.1            # 0.1 pJ per XOR
    ENERGY_HASH = 100           # 100 pJ per hash
    ENERGY_MAJORITY_VOTE = 0.5  # 0.5 pJ per vote
    
    # Cycle costs (assuming 1 GHz clock)
    CYCLES_NVM_READ = 100       # 100 cycles
    CYCLES_NVM_WRITE = 1000     # 1000 cycles
    CYCLES_SRAM = 1             # 1 cycle
    CYCLES_XOR = 1              # 1 cycle
    CYCLES_HASH = 10000         # 10K cycles for SHA-256
    CYCLES_MAJORITY = 5         # 5 cycles
    
    def __init__(self):
        """Initialize metrics tracker."""
        self.reset()
    
    def reset(self):
        """Reset all counters."""
        self.nvm_reads = 0
        self.nvm_writes = 0
        self.sram_reads = 0
        self.sram_writes = 0
        self.xor_ops = 0
        self.hash_ops = 0
        self.majority_votes = 0
        
        self.total_energy = 0.0  # pico-joules
        self.total_cycles = 0
        
        self.start_time = time.time()
    
    def record_nvm_read(self, bits):
        """Record NVM read operation."""
        self.nvm_reads += bits
        self.total_energy += bits * self.ENERGY_NVM_READ
        self.total_cycles += bits * self.CYCLES_NVM_READ
    
    def record_nvm_write(self, bits):
        """Record NVM write operation."""
        self.nvm_writes += bits
        self.total_energy += bits * self.ENERGY_NVM_WRITE
        self.total_cycles += bits * self.CYCLES_NVM_WRITE
    
    def record_sram_read(self, bits):
        """Record SRAM read operation."""
        self.sram_reads += bits
        self.total_energy += bits * self.ENERGY_SRAM_READ
        self.total_cycles += bits * self.CYCLES_SRAM
    
    def record_sram_write(self, bits):
        """Record SRAM write operation."""
        self.sram_writes += bits
        self.total_energy += bits * self.ENERGY_SRAM_WRITE
        self.total_cycles += bits * self.CYCLES_SRAM
    
    def record_xor(self, count):
        """Record XOR operations."""
        self.xor_ops += count
        self.total_energy += count * self.ENERGY_XOR
        self.total_cycles += count * self.CYCLES_XOR
    
    def record_hash(self, count=1):
        """Record hash operations."""
        self.hash_ops += count
        self.total_energy += count * self.ENERGY_HASH
        self.total_cycles += count * self.CYCLES_HASH
    
    def record_majority_vote(self, count):
        """Record majority vote operations."""
        self.majority_votes += count
        self.total_energy += count * self.ENERGY_MAJORITY_VOTE
        self.total_cycles += count * self.CYCLES_MAJORITY
    
    def get_energy_uJ(self):
        """Get total energy in micro-joules."""
        return self.total_energy / 1e6  # pJ to µJ
    
    def get_energy_mJ(self):
        """Get total energy in milli-joules."""
        return self.total_energy / 1e9  # pJ to mJ
    
    def get_time_us(self):
        """Get total time in microseconds (assuming 1 GHz)."""
        return self.total_cycles / 1000  # cycles to µs @ 1GHz
    
    def get_summary(self):
        """Get performance summary."""
        wall_time = (time.time() - self.start_time) * 1000  # ms
        
        return {
            'nvm_reads': self.nvm_reads,
            'nvm_writes': self.nvm_writes,
            'sram_ops': self.sram_reads + self.sram_writes,
            'xor_ops': self.xor_ops,
            'hash_ops': self.hash_ops,
            'majority_votes': self.majority_votes,
            'total_energy_uJ': self.get_energy_uJ(),
            'total_energy_mJ': self.get_energy_mJ(),
            'total_cycles': self.total_cycles,
            'time_us': self.get_time_us(),
            'wall_time_ms': wall_time
        }
    
    def print_summary(self, prefix=""):
        """Print performance summary."""
        summary = self.get_summary()
        
        print(f"{prefix}Performance Metrics:")
        print(f"{prefix}  NVM Reads:      {summary['nvm_reads']:,} bits")
        print(f"{prefix}  NVM Writes:     {summary['nvm_writes']:,} bits")
        print(f"{prefix}  SRAM Ops:       {summary['sram_ops']:,} bits")
        print(f"{prefix}  XOR Ops:        {summary['xor_ops']:,}")
        print(f"{prefix}  Hash Ops:       {summary['hash_ops']}")
        print(f"{prefix}  Majority Votes: {summary['majority_votes']}")
        print(f"{prefix}")
        print(f"{prefix}  Total Energy:   {summary['total_energy_uJ']:.3f} µJ ({summary['total_energy_mJ']:.6f} mJ)")
        print(f"{prefix}  Cycles:         {summary['total_cycles']:,} cycles")
        print(f"{prefix}  Compute Time:   {summary['time_us']:.2f} µs (@ 1 GHz)")
        print(f"{prefix}  Wall Time:      {summary['wall_time_ms']:.2f} ms")


def estimate_enrollment_metrics(key_length, codeword_length):
    """
    Estimate enrollment metrics.
    
    Operations:
    1. Read PUF (NVM read)
    2. Encode (SRAM + computation)
    3. Generate random mask (SRAM)
    4. XOR codeword with mask (XOR ops)
    5. Write helper data (NVM write)
    6. Write mask (NVM write)
    7. Compute hash (hash op)
    8. Write hash (NVM write)
    """
    metrics = PerformanceMetrics()
    
    # 1. PUF read
    metrics.record_nvm_read(key_length)
    
    # 2. Encode (SRAM read/write)
    metrics.record_sram_read(key_length)
    metrics.record_sram_write(codeword_length)
    
    # 3. Generate mask (SRAM write)
    metrics.record_sram_write(codeword_length)
    
    # 4. XOR
    metrics.record_xor(codeword_length)
    
    # 5. Write helper data
    metrics.record_nvm_write(codeword_length)
    
    # 6. Write mask
    metrics.record_nvm_write(codeword_length)
    
    # 7. Hash
    metrics.record_hash(1)
    
    # 8. Write hash (256 bits)
    metrics.record_nvm_write(256)
    
    return metrics


def estimate_reconstruction_metrics(key_length, codeword_length, method='xor'):
    """
    Estimate reconstruction metrics.
    
    Operations:
    1. Read PUF (NVM read)
    2. Encode (SRAM + computation)
    3. Read helper data (NVM read)
    4. Read mask (NVM read)
    5. XOR to recover reference
    6. XOR to compute syndrome
    7. XOR to correct errors
    8. Decode (majority vote for Rep-5)
    9. Hash verification
    """
    metrics = PerformanceMetrics()
    
    # 1. PUF read
    metrics.record_nvm_read(key_length)
    
    # 2. Encode
    metrics.record_sram_read(key_length)
    metrics.record_sram_write(codeword_length)
    
    # 3. Read helper data
    metrics.record_nvm_read(codeword_length)
    
    # 4. Read mask
    metrics.record_nvm_read(codeword_length)
    
    # 5. XOR to recover reference
    metrics.record_xor(codeword_length)
    
    # 6. XOR to compute syndrome
    metrics.record_xor(codeword_length)
    
    # 7. XOR to correct
    metrics.record_xor(codeword_length)
    
    # 8. Decode
    if method == 'xor':
        # Majority vote for Repetition-5
        num_blocks = key_length
        metrics.record_majority_vote(num_blocks)
    # BCH decoding would add more cycles
    
    # 9. Hash verification
    metrics.record_hash(1)
    metrics.record_nvm_read(256)  # Read stored hash
    
    return metrics


def estimate_remapping_metrics(num_weights):
    """
    Estimate crossbar remapping metrics.
    
    Operations:
    1. Read current transformed weights
    2. Read old PUF key
    3. Invert transformation (computation)
    4. Read new PUF key
    5. Apply new transformation
    6. Write new weights
    """
    metrics = PerformanceMetrics()
    
    # 1. Read weights
    metrics.record_nvm_read(num_weights)
    
    # 2-5. Transformation logic (SRAM)
    metrics.record_sram_read(num_weights * 2)
    metrics.record_sram_write(num_weights * 2)
    
    # 6. Write new weights
    metrics.record_nvm_write(num_weights)
    
    return metrics


if __name__ == '__main__':
    print("="*70)
    print("PERFORMANCE METRICS - COMPARISON")
    print("="*70)
    
    # FC1 parameters
    key_length = 784
    codeword_xor = 3920  # Repetition-5
    codeword_bch = 1651  # BCH(127,64)
    
    print(f"\nFC1 Layer: {key_length} bits")
    print(f"  XOR/Rep-5 codeword: {codeword_xor} bits")
    print(f"  BCH codeword: {codeword_bch} bits")
    
    # Enrollment
    print("\n" + "="*70)
    print("ENROLLMENT METRICS")
    print("="*70)
    
    print("\n1. XOR/Repetition-5:")
    metrics_xor_enroll = estimate_enrollment_metrics(key_length, codeword_xor)
    metrics_xor_enroll.print_summary("   ")
    
    print("\n2. BCH:")
    metrics_bch_enroll = estimate_enrollment_metrics(key_length, codeword_bch)
    metrics_bch_enroll.print_summary("   ")
    
    # Reconstruction
    print("\n" + "="*70)
    print("RECONSTRUCTION METRICS")
    print("="*70)
    
    print("\n1. XOR/Repetition-5:")
    metrics_xor_recon = estimate_reconstruction_metrics(key_length, codeword_xor, 'xor')
    metrics_xor_recon.print_summary("   ")
    
    print("\n2. BCH:")
    metrics_bch_recon = estimate_reconstruction_metrics(key_length, codeword_bch, 'bch')
    metrics_bch_recon.print_summary("   ")
    
    # Comparison
    print("\n" + "="*70)
    print("COMPARISON (Reconstruction)")
    print("="*70)
    
    xor_summary = metrics_xor_recon.get_summary()
    bch_summary = metrics_bch_recon.get_summary()
    
    print(f"\n{'Metric':<20} {'XOR/Rep-5':<15} {'BCH':<15} {'Improvement':<15}")
    print("-"*70)
    print(f"{'Energy (µJ)':<20} {xor_summary['total_energy_uJ']:<15.3f} {bch_summary['total_energy_uJ']:<15.3f} {xor_summary['total_energy_uJ']/bch_summary['total_energy_uJ']:<15.2f}×")
    print(f"{'Cycles':<20} {xor_summary['total_cycles']:<15,} {bch_summary['total_cycles']:<15,} {xor_summary['total_cycles']/bch_summary['total_cycles']:<15.2f}×")
    print(f"{'Time (µs)':<20} {xor_summary['time_us']:<15.2f} {bch_summary['time_us']:<15.2f} {xor_summary['time_us']/bch_summary['time_us']:<15.2f}×")
    print(f"{'NVM Reads (bits)':<20} {xor_summary['nvm_reads']:<15,} {bch_summary['nvm_reads']:<15,} {xor_summary['nvm_reads']/bch_summary['nvm_reads']:<15.2f}×")
    print(f"{'NVM Writes (bits)':<20} {xor_summary['nvm_writes']:<15,} {bch_summary['nvm_writes']:<15,} {'-':<15}")
    
    print("\n" + "="*70)
    print("KEY FINDING: BCH is more energy-efficient due to shorter codewords!")
    print("="*70)
