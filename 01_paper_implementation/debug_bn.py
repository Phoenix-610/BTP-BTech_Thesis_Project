"""
Run this ONCE to find the exact correct numpy formula.
It traces through the model layer by layer and compares PyTorch vs numpy.

Usage:  python debug_bn.py
"""
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from train_bnn import BNN_MNIST

# ── load model ───────────────────────────────────────────────────────────────
device = 'cpu'
ck     = torch.load('models/bnn_mnist_best.pth', map_location=device)
model  = BNN_MNIST()
model.load_state_dict(ck['model_state_dict'])
model.eval()          # ← essential: puts BN in inference mode

# ── load test data ───────────────────────────────────────────────────────────
tf = transforms.Compose([transforms.ToTensor(),
                          transforms.Normalize((0.1307,),(0.3081,))])
ds = datasets.MNIST('./data', train=False, transform=tf)
ld = DataLoader(ds, batch_size=512, shuffle=False)
imgs, labs = next(iter(ld))
x_np = imgs.numpy().reshape(-1, 784)
y_np = labs.numpy()

# ── PyTorch ground-truth (layer by layer) ────────────────────────────────────
with torch.no_grad():
    x_t = torch.tensor(x_np)
    x_t = torch.sign(x_t); x_t[x_t==0]=1

    # FC1
    W1_bin = torch.sign(model.fc1.weight)
    z1     = x_t @ W1_bin.T                    # (N,512)
    bn1_out= model.bn1(z1)                     # PyTorch BN
    a1     = torch.sign(bn1_out); a1[a1==0]=1  # binarise

    # FC2
    W2_bin = torch.sign(model.fc2.weight)
    z2     = a1 @ W2_bin.T
    bn2_out= model.bn2(z2)
    a2     = torch.sign(bn2_out); a2[a2==0]=1

    # FC3
    W3_bin = torch.sign(model.fc3.weight)
    z3     = a2 @ W3_bin.T
    bn3_out= model.bn3(z3)

    pt_preds = bn3_out.argmax(1).numpy()
    pt_acc   = 100.*np.mean(pt_preds == y_np)
    print(f"PyTorch layer-by-layer accuracy: {pt_acc:.2f}%  ← ground truth\n")

# ── Print raw BN parameters ──────────────────────────────────────────────────
print("=== BN1 raw parameters (first 5 neurons) ===")
with torch.no_grad():
    g = model.bn1.weight.numpy()
    b = model.bn1.bias.numpy()
    m = model.bn1.running_mean.numpy()
    v = model.bn1.running_var.numpy()
    e = model.bn1.eps
print(f"  gamma : {g[:5]}")
print(f"  beta  : {b[:5]}")
print(f"  mu    : {m[:5]}")
print(f"  var   : {v[:5]}")
print(f"  eps   : {e}")

# ── Manually verify BN formula for ONE neuron ────────────────────────────────
print("\n=== Manual check: neuron 0, sample 0 ===")
with torch.no_grad():
    z1_np  = z1.numpy()
    bn_np  = bn1_out.numpy()

k = 0   # neuron index
i = 0   # sample index
z_val  = z1_np[i, k]
std    = np.sqrt(v[k] + e)
bn_val_manual = (z_val - m[k]) / std * g[k] + b[k]
bn_val_torch  = bn_np[i, k]
print(f"  z[{i},{k}]                = {z_val:.4f}")
print(f"  PyTorch BN output        = {bn_val_torch:.4f}")
print(f"  Manual formula           = {bn_val_manual:.4f}  ← should match above")
print(f"  Match: {np.isclose(bn_val_manual, bn_val_torch)}")

# ── Derive threshold: BN(z)=0 when z = ? ─────────────────────────────────────
# (z - mu)/std * gamma + beta = 0
# z = mu - beta * std / gamma
B_k_formula = m[k] - b[k] * std / g[k]
print(f"\n  Threshold B_k (formula) = {B_k_formula:.4f}")
print(f"  sign(BN(z)) via PyTorch = {np.sign(bn_val_torch):.0f}")
print(f"  sign(z - B_k)           = {np.sign(z_val - B_k_formula):.0f}")
print(f"  sign(gamma)*sign(z-B_k) = {np.sign(g[k])*np.sign(z_val - B_k_formula):.0f}")

# ── Test numpy implementations ────────────────────────────────────────────────
W  = np.load('models/bnn_weights.npz')
B  = np.load('models/bn_params.npz')
weights = {k: W[k] for k in ['fc1','fc2','fc3']}

def sign_np(x):
    s = np.sign(x); s[s==0]=1; return s

def run(thresh_fn_name):
    x = sign_np(x_np)
    for name in ['fc1','fc2','fc3']:
        W_   = weights[name]
        g_   = B[f'{name}_gamma']
        b_   = B[f'{name}_beta']
        m_   = B[f'{name}_mu']
        v_   = B[f'{name}_var']
        eps_ = float(B['epsilon'])
        std_ = np.sqrt(v_ + eps_)
        z_   = x @ W_.T

        if thresh_fn_name == 'v1_old':
            # OLD (wrong): B_k = -beta/sqrt(var+eps)*gamma + mu
            B_k = -b_ / std_ * g_ + m_
            x   = sign_np(z_ - B_k)

        elif thresh_fn_name == 'v2_mu_minus':
            # B_k = mu - beta*std/gamma,  no gamma-sign
            B_k = m_ - b_ * std_ / g_
            x   = sign_np(z_ - B_k)

        elif thresh_fn_name == 'v3_gamma_sign':
            # B_k = mu - beta*std/gamma,  WITH gamma-sign flip
            B_k = m_ - b_ * std_ / g_
            x   = np.sign(g_) * sign_np(z_ - B_k)
            x[x==0]=1

        elif thresh_fn_name == 'v4_direct_bn':
            # Compute full BN output, then sign
            bn_out = (z_ - m_) / std_ * g_ + b_
            x      = sign_np(bn_out)

    return 100.*np.mean(np.argmax(x, axis=1) == y_np)

print("\n=== Accuracy of each numpy formula ===")
print(f"  v1_old      (-beta/std*gamma+mu, no gflip)   : {run('v1_old'):.2f}%")
print(f"  v2_mu_minus (mu-beta*std/gamma, no gflip)    : {run('v2_mu_minus'):.2f}%")
print(f"  v3_gamma_sign (mu-beta*std/gamma, +gflip)    : {run('v3_gamma_sign'):.2f}%")
print(f"  v4_direct_bn  (full BN output, then sign)    : {run('v4_direct_bn'):.2f}%  ← should match PyTorch")
print(f"\n  PyTorch ground truth                         : {pt_acc:.2f}%")
