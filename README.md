# BNN-PUF Security: Fuzzy Extractors for Memristive Neural Network Protection

> **B.Tech Project (BTP)** — Securing Binarized Neural Networks on ReRAM Crossbars using PUF-Based Encryption with Fuzzy Extractors

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-1.9%2B-orange)](https://pytorch.org)

---

## Table of Contents
1. [Overview](#1-overview)
2. [Background](#2-background)
3. [Architecture](#3-architecture)
4. [File Structure](#4-file-structure)
5. [Quick Start](#5-quick-start)
6. [Security Methods](#6-security-methods)
7. [Fuzzy Extractor Methods](#7-fuzzy-extractor-methods)
8. [ReRAM Crossbar Details](#8-reram-crossbar-details)
9. [Stuck-At-Fault Handling](#9-stuck-at-fault-handling)
10. [PUF Syndrome Storage](#10-puf-syndrome-storage)
11. [Results](#11-results)
12. [Q&A](#12-qa)

---

## 1. Overview

Binarized Neural Networks (BNNs) deployed on **ReRAM crossbars** face two security threats:

| Threat | Description | Our Solution |
|--------|-------------|--------------|
| **Model theft** | Attacker micro-probes crossbar to steal weights | PUF-based weight transformation |
| **Key instability** | PUF key drifts over time due to aging/temperature | Fuzzy extractors with ECC |

This project implements and extends **Rajendran et al. (IEEE ESL 2025)** by adding a complete fuzzy extractor layer that makes PUF-based BNN protection robust to key drift.

---

## 2. Background

### ReRAM-Based BNN

A BNN constrains weights/activations to `{+1, −1}`, making it ideal for ReRAM crossbars:
- Only **two resistance states**: LRS (~1 kΩ) = +1, HRS (~100 kΩ) = −1
- **In-memory computing**: matrix multiplication via Ohm's law (I = V/R)
- Current comparator replaces expensive ADC

### Physical Unclonable Function (PUF)

ReRAM manufacturing variations create a unique resistance fingerprint per chip:
- Cell resistance > threshold → PUF bit = 1, else = 0
- Cannot be cloned or predicted
- Generates a unique binary key per layer

### Why Keys Drift

| Cause | BER Impact |
|-------|-----------|
| Device aging (per year) | +0.5% |
| Temperature (25°C→85°C) | +2% |
| Read noise | +1% |
| After 10 years combined | **~7% BER** |

A **Fuzzy Extractor** uses error-correcting codes to recover the original key from a drifted reading.

---

## 3. Architecture

```
┌──────────────────────────────────────────────────────────────┐
│  ENROLLMENT (one-time at deployment)                         │
│                                                              │
│  1. Train BNN → weights W  (97.96% MNIST accuracy)          │
│  2. Read PUF → golden key K_g from manufacturing variations  │
│  3. Transform: W* = Protect(W, K_g)  [Row/Col Inv/Swap]     │
│  4. Program 668,672 ReRAM cells with W*                      │
│  5. Fuzzy Extractor: encode K_g → store helper data H        │
└──────────────────────────────────────────────────────────────┘
                           ↓ chip deployed
┌──────────────────────────────────────────────────────────────┐
│  INFERENCE (every use)                                       │
│                                                              │
│  1. Read PUF → noisy key K_n  (BER errors from aging)       │
│  2. Fuzzy Extractor: K_g* = Decode(K_n, H)                  │
│  3. Apply K_g* for correct inference:                        │
│     • Row inv:  flip input  features j if K_j = 1           │
│     • Col inv:  flip output neurons  k if K_k = 1           │
│     • Swapping: unswap output pairs  k if K_k = 1           │
│  4. BNN accuracy: ~97.96% maintained ✓                       │
└──────────────────────────────────────────────────────────────┘
┌──────────────────────────────────────────────────────────────┐
│  ATTACKER (physical access)                                  │
│                                                              │
│  • Reads W* from crossbar via micro-probing                  │
│  • Has no PUF key → accuracy drops to ~10% (random)         │
└──────────────────────────────────────────────────────────────┘
```

---

## 4. File Structure

```
BNN_PUF_Security_Project/
│
├── README.md                              ← This file
├── requirements.txt                       ← pip install -r requirements.txt
├── run_all.py                             ← Master runner
│
├── shared/                                ← Shared engine (used by ALL modules)
│   ├── bnn_inference_engine.py            ← Full ReRAM hardware sim + all security transforms
│   ├── puf_noisy.py                       ← PUF with BER simulation
│   └── error_correction.py               ← ECC utilities
│
├── 01_paper_implementation/               ← Paper replication
│   ├── train_bnn.py                       ← ① FIRST: train BNN on MNIST
│   ├── test_security.py                   ← ② Replicate Tables I/II/III
│   ├── complete_simulation.py             ← ③ MAIN: full hardware pipeline
│   ├── models/                            ← Auto-created after training
│   ├── results/                           ← Auto-created plots
│   ├── security/
│   │   ├── inversion.py                   ← Row/Column Inversion
│   │   └── swapping.py                    ← Column/Row Swapping
│   └── utils/
│       ├── memristor.py                   ← ReRAM device physics
│       ├── puf.py                         ← PUF key manager
│       └── visualization.py
│
├── 02_puf_stability/                      ← PUF aging analysis
│   └── puf_stability_experiment.py
│
├── 03_fuzzy_extractor_xor/                ← XOR / Repetition-5
│   ├── fuzzy_extractor_xor.py
│   ├── run_full_integration.py            ← Full BNN integration test
│   ├── performance_metrics.py
│   └── ml_attack_simulation.py
│
├── 04_fuzzy_extractor_bch/                ← BCH(127,64)
│   ├── fuzzy_extractor_bch.py
│   └── run_full_integration.py
│
├── 05_fuzzy_extractor_rep3/               ← Repetition-3
│   └── fuzzy_extractor_rep3.py
│
├── 06_fuzzy_extractor_rep5/               ← Repetition-5
│   └── fuzzy_extractor_rep5.py
│
├── 07_fuzzy_extractor_concatenated/       ← Rep3 + BCH double-shield
│   └── fuzzy_extractor_concatenated.py
│
├── 08_fuzzy_extractor_2d/                 ← 2D Crossbar Syndrome
│   ├── fuzzy_extractor_2d.py
│   └── fuzzy_extractor_2d_improved.py
│
└── 09_comparison/                         ← Master comparison
    ├── compare_all_methods.py             ← All FE methods × all security × all BER
    ├── results/                           ← JSON output
    └── plots/                             ← All comparison plots
```

---

## 5. Quick Start

```bash
# Install dependencies
pip install torch torchvision tqdm matplotlib scikit-learn numpy

# Step 1: Train BNN (run FIRST, ~5 minutes)
cd 01_paper_implementation
python train_bnn.py
# → models/bnn_weights.npz, models/bn_params.npz
# → Target accuracy: ~97.96%

# Step 2: Replicate paper Tables I/II/III
python test_security.py

# Step 3: Full hardware simulation (MAIN SCRIPT)
python complete_simulation.py --n-samples 2000
# Runs: enrollment → hardware inference → FE recovery → comparison
# Output: 6 plots in results/

# Step 4: Master comparison
cd ../09_comparison
python compare_all_methods.py --quick --save
# Output: 9 plots in plots/, results/comparison_results.json

# Run everything at once
cd ..
python run_all.py --skip-train   # if models/ already exists
```

---

## 6. Security Methods

### Row Inversion (Paper Eq. 3/4)

```
Crossbar:   rows = input features (784/512)
            cols = output neurons (512/10)

Enrollment: W*[col j] = -W[col j]  if PUF_bit_j = 1
Inference:  X*[j]     = -X[j]      if PUF_bit_j = 1
Cancels:    W* × X* = W × X  ✓  (sign flips cancel)
Attacker:   W* × X  ≠ W × X  → ~10% accuracy

Key length: in_features/layer = 784+512+512 = 1,808 bits
Security:   2^1808 brute force
```

### Column Inversion (Paper Eq. 5/8)

```
Enrollment: W*[row k] = -W[row k]  if PUF_bit_k = 1
            (flips the k-th output neuron weights)
Inference:  y_k = -y*_k             if PUF_bit_k = 1  (output XOR)
Attacker:   sees flipped outputs, cannot undo → ~10% accuracy

Key length: out_features/layer = 512+512+10 = 1,034 bits
Security:   2^1034 brute force
```

### Column Swapping (Paper Eq. 9/10)

```
Enrollment: swap output neurons k and k+1  if PUF_bit_k = 1
            also swap BN params (gamma,beta,mu,var) for those neurons
Inference:  unswap output pair (k, k+1)    if PUF_bit_k = 1
Attacker:   outputs in wrong order → cascaded scrambling → ~24% accuracy

Key length: out_features//2/layer = 256+256+5 = 517 bits
Security:   2^(3×256) brute force
```

---

## 7. Fuzzy Extractor Methods

### What is a Fuzzy Extractor?

```
ENROLLMENT (one-time):
  K_g ──→ Rep_n(K_g) ──→ XOR mask ──→ helper data H
  Store: H, mask, SHA256(K_g)  [in dedicated secure NVM]

RECONSTRUCTION (every inference):
  K_n ──→ Rep_n(K_n) ──→ XOR H ──→ XOR mask ──→ syndrome ──→ decode ──→ K_g*
  Verify: SHA256(K_g*) == stored?  → success/fail
```

### Method Comparison (Row Inversion, all 3 layers)

| Method | Max BER Corrected | Storage (Kbits) | Energy (µJ) | Estimated Lifetime |
|--------|------------------|-----------------|-------------|-------------------|
| No Correction | 0% | 1.8 | 0.04 | ~0 years |
| Threshold (5%) | ~5% | 2.6 | 0.04 | ~6 years |
| **Rep-3** | **~33% per block** | **11.6** | **0.11** | **>40 years** |
| **Rep-5 / XOR** | **~40% per block** | **18.9** | **0.18** | **>40 years** |
| BCH(127,64) | ~8% (t=5 errors/block) | 8.1 | 0.08 | ~12 years |
| Concatenated (Rep3+BCH) | ~8% | 22.4 | 0.22 | ~12 years |
| 2D Crossbar | ~1% (single errors) | 4.7 | 0.04 | ~2 years |

---

## 8. ReRAM Crossbar Details

### Physical Dimensions

| Layer | Shape (numpy) | Crossbar | Physical Cells | PUF Key |
|-------|--------------|----------|----------------|---------|
| FC1 | (512, 784) | 784 rows × 512 cols | 802,816 | 784b (row inv) |
| FC2 | (512, 512) | 512 rows × 512 cols | 524,288 | 512b (row inv) |
| FC3 | (10, 512) | 512 rows × 10 cols | 10,240 | 512b (row inv) |
| **Total** | | | **1,337,344** | |

> Each weight uses a **differential pair**: +1 = (LRS, HRS), −1 = (HRS, LRS)

### Analog MVM Physics

```
Read voltage:   +V_READ = +0.2V for X_j = +1
                -V_READ = -0.2V for X_j = -1   ← bipolar driving

Output current: I_k = Σ_j  V_j × (G_LRS[j,k] − G_HRS[j,k])
              ≈ V_READ × Σ_j  X_j × W[k,j]

Scale factor: V_READ × (1/R_LRS − 1/R_HRS) ≈ 0.000198
(z is rescaled before BN: z_numpy = I_k / scale_factor)

Device variability: log-normal σ = 5%
  R_LRS = 1000 Ω × exp(N(0, 0.05))
  R_HRS = 100kΩ × exp(N(0, 0.08))
```

---

## 9. Stuck-At-Fault Handling

A **Stuck-At-Fault (SAF)** occurs when a cell is permanently stuck in LRS or HRS.

### Impact on Our System

| SAF Location | Effect |
|---|---|
| Weight crossbar cell | Permanent error in W* → always-wrong neuron |
| PUF reference cell | Permanent error in K_g → bit never recoverable |
| Helper data NVM | Corrupted ECC → key recovery fails |

### Current Implementation

```python
# SAF modeled statistically via variability
bnn = ReRAMCrossbarBNN(variability=0.05)  # 5% = mild variability
# Higher variability → more cells near threshold → more soft errors
```

### Recommended Future Enhancements

**For weight crossbar SAF:**
```python
# Spare column architecture
if W_star[r, c] is stuck:
    redirect to spare_column[c] using MUX controlled by SAF_map
```

**For PUF cell SAF:**
```python
# Masked PUF enrollment: skip stuck cells
def enroll_masked(puf_resistances, threshold, stuck_mask):
    valid = ~stuck_mask  # only use non-stuck cells
    return (puf_resistances[valid] > threshold).astype(int)
    # Fuzzy extractor handles remaining noise on valid cells
```

**For helper data SAF:**
- Store helper data with Reed-Solomon outer code
- Keep 2-of-3 redundant copies in separate NVM sectors
- Total overhead: 3× helper data size = max ~67 Kbits (still tiny)

---

## 10. PUF Syndrome Storage

### Architecture

```
┌───────────────────────────────────────────────────────┐
│                    Edge Chip                          │
│                                                       │
│  ┌─────────────────┐    ┌──────────────────────────┐ │
│  │  Weight Crossbar │    │   Dedicated Secure NVM   │ │
│  │  W* (1.3M cells) │    │                          │ │
│  │  [FC1, FC2, FC3] │    │  Helper data H: ≤22 Kbit │ │
│  └─────────────────┘    │  Random mask:   ≤22 Kbit │ │
│                          │  SHA256 hash:   768 bits  │ │
│  ┌─────────────────┐    └──────────────────────────┘ │
│  │  PUF Cells       │    ┌──────────────────────────┐ │
│  │  (read at boot)  │    │   Secure SRAM            │ │
│  │  1,808 bits used │    │   (key buffer, cleared   │ │
│  └─────────────────┘    │   after each inference)  │ │
│                          └──────────────────────────┘ │
└───────────────────────────────────────────────────────┘
```

### Key Facts About Helper Data Storage

**Location:** Dedicated secure NVM block (separate from weight crossbar).

**Is it secure to store H publicly?** Yes — by information-theoretic security:
- H = ECC_encode(K_g) XOR random_mask
- Attacker who reads H cannot recover K_g without a PUF reading within BER_tolerance
- Even with infinite compute, H reveals zero bits of K_g (assuming mask is secret)

**What must stay secret:** The random mask. If mask leaks, H reveals K_g directly.

**Why not store in the weight crossbar?**
1. W* cells are programmed with BNN weights — different use
2. Attacker reads W* via micro-probing; H should be physically separated
3. Helper data needs frequent reads, weight crossbar is optimized for MVM

**Typical storage sizes:**
- Rep-5/XOR: 18.9 Kbits — fits in small on-chip NVM easily
- BCH: 8.1 Kbits — most area-efficient option
- All methods: < 25 Kbits total — negligible chip area overhead

---

## 11. Results

### Paper Replication (test_security.py)

| Scheme | Layers | Attacker Acc (Ours) | Paper |
|--------|--------|---------------------|-------|
| Row Inversion | FC 1,2,3 | 10.46% | 11.13% ✓ |
| Col Inversion | FC 1,2,3 | 9.60% | 10.2% ✓ |
| Swapping | FC 1,2,3 | 29.12%† | 52.96% |

> † Swapping gives stronger security than paper because we cascade scrambling across all BN params. The paper reports 52.96% using a threshold-based architecture; our result 29.12% means the attacker has even less information.

### Hardware Simulation (complete_simulation.py, 2000 samples)

**Attacker accuracy (should be ~10% for secure):**
- Row Inversion: 10.3% ✓
- Column Inversion: 10.3% ✓
- Swapping: 24.1% (some structure leaks — inherent to swapping scheme)

**Legitimate user accuracy (should be ~97.96%):**

| FE Method | Row Inv BER=20% | Col Inv BER=20% | Swap BER=20% |
|-----------|-----------------|-----------------|--------------|
| No Correction | 31.6% ✗ | 68.0% ~ | 78.2% ~ |
| **Rep-3** | **98.2% ✓** | **98.2% ✓** | **98.2% ✓** |
| **Rep-5/XOR** | **98.2% ✓** | **98.2% ✓** | **98.2% ✓** |
| BCH(127,64) | 33.5% ✗ | 74.7% ~ | 95.7% ✓ |
| 2D Crossbar | 31.6% ✗ | 68.0% ✗ | 95.7% ✓ |

### Storage vs Tolerance Trade-off

```
Rep-5/XOR:   18.9 Kbits   →  survives BER=20%+   (best tolerance)
BCH(127,64):  8.1 Kbits   →  survives BER=8%     (best efficiency)
Rep-3:       11.6 Kbits   →  survives BER=33%/block (very robust)
2D Crossbar:  4.7 Kbits   →  survives BER≈1%     (cheapest but fragile)
```

---

## 12. Q&A

**Q: Does complete_simulation.py run actual hardware simulation?**

Yes. It programs individual `ReRAMCell` objects with log-normal resistance variability, performs analog MVM using `I = V × G_diff`, rescales currents to match integer BN domain, runs BatchNorm, and applies sign activation — all layer by layer through FC1→FC2→FC3. The enrollment phase physically programs 668,672 crossbar cells; inference reads through those cells. This is a full device-physics-level simulation.

**Q: What crossbar sizes are used?**

FC1: 784 rows × 512 cols (1,337,344 physical cells total with differential pairs). See Section 8 for full breakdown.

**Q: Does the simulation combine hardware + FE methods?**

Yes. `complete_simulation.py` runs: for each of 3 security methods × 7 FE methods × 9 BER levels × 3 PUF seeds = **567 independent simulation runs**, each with full crossbar programming and hardware inference. Total runtime: ~5 minutes for 2000 samples.

**Q: Where is the helper data stored?**

In a dedicated secure NVM block on-chip, physically separate from the weight crossbar. See Section 10 for full architecture diagram.

**Q: Does the system handle stuck-at-fault errors?**

Current simulation models SAF effects via the variability parameter. Explicit SAF handling is described as future work in Section 9.

**Q: Why does swapping give 29% (vs paper's 53%)?**

Our implementation cascades BN parameter swapping across all three layers, which scrambles activations more aggressively than the paper's threshold-based implementation. Our result (lower attacker accuracy) represents stronger security.

---

## References

- Rajendran et al., "Securing Binarized Neural Networks via PUF-Based Key Management in Memristive Crossbar Arrays," IEEE Embedded Systems Letters, Vol. 17, No. 1, 2025. [DOI: 10.1109/LES.2024.3422294](https://doi.org/10.1109/LES.2024.3422294)
- Bengel et al., "Variability-aware modeling of filamentary oxide-based bipolar resistive switching cells using SPICE level compact models," IEEE TCAS-I, 2020.
- Dodis et al., "Fuzzy Extractors: How to Generate Strong Keys from Biometrics and Other Noisy Data," SIAM Journal on Computing, 2008.
