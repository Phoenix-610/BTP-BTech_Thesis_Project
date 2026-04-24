"""
Security Testing Script – fast batch numpy mode
Replicates Tables I, II, III from the paper.

IMPORTANT – How each attacker model works:

ROW INVERSION (paper eq 3/4):
  - W* has columns j flipped where R_j=1  (input-side transform)
  - Correct inference: ALSO flips input X[j], so W* @ X* = W @ X  (cancels out)
  - ATTACKER view: reads W* from crossbar, feeds ORIGINAL X (no PUF key)
    → W* @ X ≠ W @ X  →  wrong output
  Fix: flip W columns, do NOT flip x.

COLUMN INVERSION (paper eq 5/7/8):
  - W* has rows k flipped where R_k=1  (output-side transform)
  - BN* is adjusted so that sign(BN*(W*x)) = -sign(BN(Wx))  for protected k
  - Correct inference: applies XOR on output bits (eq 8)  → recovers correct y
  - ATTACKER view: uses W* + BN*, has NO XOR corrector
    → output k is flipped for protected neurons  →  wrong activations/logits
  Fix: run correct inference, then flip output bits where R_k=1.

SWAPPING (paper eq 9/10):
  - W* has adjacent output-neuron pairs (i, i+1) swapped where R_k=1
  - BN* has corresponding BN params swapped too
  - Correct inference: swaps outputs back (eq 10)  → recovers correct y
  - ATTACKER view: uses swapped W* + BN*, has NO swap-back corrector
    → outputs come out in wrong order  →  scrambled activations/logits
  Fix: run inference with swapped W* and BN*, do NOT swap outputs back.

Final layer (fc3) has binarize=False → soft logits for argmax (matches PyTorch).
"""
import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os, sys, time

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils.puf import PUFKeyManager
from utils.visualization import visualize_security_results, visualize_weight_transformation


# ─────────────────────────────────────────────────────────────────────────────
# Core helpers
# ─────────────────────────────────────────────────────────────────────────────
def sign_np(x):
    s = np.sign(x); s[s == 0] = 1; return s

def apply_bn(z, bp, binarize=True):
    """
    PyTorch BN: out = (z - mu) / sqrt(var+eps) * gamma + beta
    binarize=True  → sign(out)  for hidden layers
    binarize=False → out        for final classification layer (soft logits)
    """
    out = (z - bp['mu']) / np.sqrt(bp['var'] + bp['eps']) * bp['gamma'] + bp['beta']
    return sign_np(out) if binarize else out

# Which layers binarize their output (matches BNN_MNIST.forward exactly)
BINARIZE = {'fc1': True, 'fc2': True, 'fc3': False}

def forward_layer(x, W, bp, name):
    z = x @ W.T
    return apply_bn(z, bp, binarize=BINARIZE[name])

def baseline_forward(x_batch, weights, bn_params):
    x = sign_np(x_batch)
    for name in ['fc1', 'fc2', 'fc3']:
        x = forward_layer(x, weights[name], bn_params[name], name)
    return x

def accuracy(logits, y):
    return 100. * np.mean(np.argmax(logits, axis=1) == y)


# ─────────────────────────────────────────────────────────────────────────────
# Data + weight loaders
# ─────────────────────────────────────────────────────────────────────────────
def load_test_data():
    tf = transforms.Compose([transforms.ToTensor(),
                              transforms.Normalize((0.1307,), (0.3081,))])
    ds = datasets.MNIST('./data', train=False, download=True, transform=tf)
    ld = DataLoader(ds, batch_size=10000, shuffle=False)
    imgs, labs = next(iter(ld))
    return imgs.numpy().reshape(-1, 784), labs.numpy()

def load_weights_and_bn():
    W = np.load('models/bnn_weights.npz')
    B = np.load('models/bn_params.npz')
    weights = {k: W[k] for k in ['fc1', 'fc2', 'fc3']}
    bn_params = {}
    for l in ['fc1', 'fc2', 'fc3']:
        bn_params[l] = dict(
            gamma = B[f'{l}_gamma'].copy(),
            beta  = B[f'{l}_beta'].copy(),
            mu    = B[f'{l}_mu'].copy(),
            var   = B[f'{l}_var'].copy(),
            eps   = float(B['epsilon'])
        )
    return weights, bn_params


# ─────────────────────────────────────────────────────────────────────────────
# ATTACKER VIEW SIMULATIONS
# ─────────────────────────────────────────────────────────────────────────────

def attacker_row_inversion(x_batch, weights, bn_params, keys, tlayers):
    """
    THE BUG THAT WAS CAUSING 97.84% FOR ALL CONFIGS:
    Old code flipped BOTH W columns AND x, which cancelled out perfectly.
    
    Correct attacker view: W* has columns flipped (stored in crossbar),
    but attacker feeds ORIGINAL x. They don't have the PUF key to flip x.
    → W* @ x_original ≠ W @ x  →  wrong MVM output  →  near-random accuracy
    
    Key length = in_features (one bit per input neuron j).
    """
    x = sign_np(x_batch.copy())
    for name in ['fc1', 'fc2', 'fc3']:
        W = weights[name].copy()                   # (out, in)
        if name in tlayers and name in keys:
            flip = (keys[name] == 1)               # in_features bits
            W[:, flip] = -W[:, flip]               # W* = flip column j of W
            # ← attacker does NOT flip x, has no key
        x = forward_layer(x, W, bn_params[name], name)
    return x


def attacker_column_inversion(x_batch, weights, bn_params, keys, tlayers):
    """
    Column inversion stores W* (rows flipped) + adjusted BN* in crossbar.
    The BN adjustment ensures sign(BN*(W*x)) = -sign(BN(Wx)) for protected k.
    Correct inference applies XOR (eq 8) to get right answer.
    
    Attacker has W* + BN* but does NOT apply XOR correction.
    Simplest correct model: run clean inference, then flip output bits
    for protected neurons. This is exactly what "no XOR correction" means.
    
    Key length = out_features (one bit per output neuron k).
    """
    x = sign_np(x_batch.copy())
    for name in ['fc1', 'fc2', 'fc3']:
        # Run correct inference with original weights
        x = forward_layer(x, weights[name], bn_params[name], name)
        if name in tlayers and name in keys:
            mask = (keys[name] == 1)               # out_features bits
            x[:, mask] = -x[:, mask]               # attacker gets FLIPPED outputs
            # (no XOR correction available to attacker)
    return x


def attacker_swapping(x_batch, weights, bn_params, keys, tlayers):
    """
    Swapping stores W* (adjacent rows swapped) + BN* (BN params swapped) in crossbar.
    Correct inference swaps outputs back (eq 10) to recover correct y.
    
    Attacker has W* + BN* but does NOT swap outputs back.
    Model: run inference with swapped W* and BN* — the output comes out
    in the wrong order, creating scrambled activations for subsequent layers.
    
    Key length = out_features // 2 (one bit per adjacent pair of output neurons).
    """
    x = sign_np(x_batch.copy())
    for name in ['fc1', 'fc2', 'fc3']:
        W  = weights[name].copy()
        bp = {k: v.copy() if isinstance(v, np.ndarray) else v
              for k, v in bn_params[name].items()}
        if name in tlayers and name in keys:
            key      = keys[name]
            out_size = W.shape[0]
            for i in range(0, out_size - 1, 2):
                ki = i // 2
                if ki < len(key) and key[ki] == 1:
                    W[[i, i+1]] = W[[i+1, i]]              # swap rows of W
                    for arr in ['gamma', 'beta', 'mu', 'var']:
                        bp[arr][[i, i+1]] = bp[arr][[i+1, i]]  # swap BN params
            # Attacker does NOT swap outputs back → scrambled activations
        x = forward_layer(x, W, bp, name)
    return x


# ─────────────────────────────────────────────────────────────────────────────
# Key helpers
# ─────────────────────────────────────────────────────────────────────────────
def key_len(method, weights, layer):
    out_f, in_f = weights[layer].shape
    if method == 'row_inversion':    return in_f        # one bit per input neuron
    if method == 'column_inversion': return out_f       # one bit per output neuron
    if method == 'swapping':         return out_f // 2  # one bit per output pair
    return 0

def make_keys(puf, method, weights, layers, offset=0):
    return {l: puf.puf.generate_response(f'{l}_{offset}',
                                          key_len(method, weights, l))
            for l in layers}

def evaluate(x_all, y_all, weights, bn_params, method, keys, tlayers):
    if not tlayers:
        return accuracy(baseline_forward(x_all, weights, bn_params), y_all)
    fn = {'row_inversion':    attacker_row_inversion,
          'column_inversion': attacker_column_inversion,
          'swapping':         attacker_swapping}[method]
    return accuracy(fn(x_all, weights, bn_params, keys, tlayers), y_all)


# ─────────────────────────────────────────────────────────────────────────────
# Main experiment — replicates Tables I / II / III
# ─────────────────────────────────────────────────────────────────────────────
def test_security_scheme(x_all, y_all, weights, bn_params,
                         method='row_inversion', num_puf_keys=10):
    print(f"\n{'='*70}")
    print(f"  Security Scheme: {method.upper()}")
    print(f"{'='*70}")

    configs = [
        {'name': 'None (without PUF protection)', 'layers': []},
        {'name': 'FC 1',     'layers': ['fc1']},
        {'name': 'FC 2',     'layers': ['fc2']},
        {'name': 'FC 3',     'layers': ['fc3']},
        {'name': 'FC 1,2,3', 'layers': ['fc1', 'fc2', 'fc3']},
    ]
    results  = {}
    key_lens = {}

    for cfg in configs:
        name, layers = cfg['name'], cfg['layers']
        if not layers:
            a = evaluate(x_all, y_all, weights, bn_params, method, {}, [])
            results[name]  = a
            key_lens[name] = 0
            print(f"  {name:<35}  acc={a:.2f}%  key_bits=0")
        else:
            accs = []
            kl   = sum(key_len(method, weights, l) for l in layers)
            for kid in range(num_puf_keys):
                puf  = PUFKeyManager(seed=kid * 137 + 1)
                keys = make_keys(puf, method, weights, layers, offset=kid)
                accs.append(evaluate(x_all, y_all, weights, bn_params,
                                     method, keys, layers))
            avg, std = float(np.mean(accs)), float(np.std(accs))
            results[name]  = avg
            key_lens[name] = kl
            print(f"  {name:<35}  acc={avg:.2f}%±{std:.2f}  key_bits={kl}")

    # paper comparison column
    paper = {
        'row_inversion':    {'FC 1':'9.83','FC 2':'8.28','FC 3':'13.49','FC 1,2,3':'11.13'},
        'column_inversion': {'FC 1':'10.71','FC 2':'7.35','FC 3':'13.8','FC 1,2,3':'10.2'},
        'swapping':         {'FC 1':'79.79','FC 2':'88.4','FC 3':'94.57','FC 1,2,3':'52.96'},
    }

    print(f"\n{'='*70}")
    print(f"  TABLE – {method.upper()}")
    print(f"{'='*70}")
    print(f"  {'Layer(s)':<35} {'Key bits':>10}   {'Ours':>8}   {'Paper':>8}")
    print(f"  {'-'*65}")
    for cfg in configs:
        n = cfg['name']
        pval = paper[method].get(n, 'N/A')
        print(f"  {n:<35} {key_lens[n]:>10}   {results[n]:>7.2f}%   {pval:>7}%")
    print(f"{'='*70}")

    os.makedirs('results', exist_ok=True)
    np.savez(f'results/{method}_results.npz',
             configs    =[c['name'] for c in configs],
             accuracies =[results[c['name']] for c in configs],
             key_lengths=[key_lens[c['name']] for c in configs])
    visualize_security_results(
        results, save_path=f'results/{method}_security_results.png')
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Visualise transformations
# ─────────────────────────────────────────────────────────────────────────────
def visualize_transformations(weights):
    print("\nCreating transformation visualizations...")
    os.makedirs('results/visualizations', exist_ok=True)
    W_s = weights['fc1'][:50, :50]
    for tag, label in [('row_inversion',    'Row Inversion'),
                       ('column_inversion', 'Column Inversion'),
                       ('swapping',         'Column Swapping')]:
        puf = PUFKeyManager(seed=99)
        kl  = W_s.shape[1] if tag == 'row_inversion' else W_s.shape[0]
        if tag == 'swapping': kl = W_s.shape[0] // 2
        key = puf.puf.generate_response(f'vis_{tag}', kl)
        Wt  = W_s.copy()
        if   tag == 'row_inversion':    Wt[:, key==1] = -Wt[:, key==1]
        elif tag == 'column_inversion': Wt[key==1]    = -Wt[key==1]
        elif tag == 'swapping':
            for i in range(0, Wt.shape[0]-1, 2):
                if i//2 < len(key) and key[i//2] == 1:
                    Wt[[i, i+1]] = Wt[[i+1, i]]
        visualize_weight_transformation(W_s, Wt, key, method_name=label,
            save_path=f'results/visualizations/{tag}_transform.png')
    print("  Saved to results/visualizations/")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "="*70)
    print("  BNN MEMRISTOR SECURITY EVALUATION  –  batch numpy mode")
    print("="*70)

    if not os.path.exists('models/bnn_weights.npz'):
        print("\nERROR: models/bnn_weights.npz not found.")
        print("Run:  python train_bnn.py  first.\n"); sys.exit(1)

    print("\nLoading MNIST test set ...")
    x_all, y_all = load_test_data()

    print("Loading weights & BN params ...")
    weights, bn_params = load_weights_and_bn()
    for k, v in weights.items():
        print(f"  {k}: {v.shape}")

    print("\nBaseline accuracy (no security, target ~96-98%) ...")
    t0 = time.time()
    a  = accuracy(baseline_forward(x_all, weights, bn_params), y_all)
    print(f"  Baseline: {a:.2f}%   ({time.time()-t0:.1f}s)")
    if a < 80:
        print("  !! Too low — delete models/*.npz and *.pth then re-run train_bnn.py")
        sys.exit(1)

    NUM_KEYS = 10
    test_security_scheme(x_all, y_all, weights, bn_params,
                         method='row_inversion',    num_puf_keys=NUM_KEYS)
    test_security_scheme(x_all, y_all, weights, bn_params,
                         method='column_inversion', num_puf_keys=NUM_KEYS)
    test_security_scheme(x_all, y_all, weights, bn_params,
                         method='swapping',         num_puf_keys=NUM_KEYS)
    visualize_transformations(weights)

    print("\n" + "="*70)
    print("  DONE – results in  results/")
    print("="*70 + "\n")

if __name__ == '__main__':
    main()
