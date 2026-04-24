"""
Train BNN on MNIST and save weights + BN parameters.

Architecture: Input(784) → FC1(512)+BN → sign → FC2(512)+BN → sign → FC3(10)+BN
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm


# ── binarisation ─────────────────────────────────────────────────────────────
class _BinAct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): ctx.save_for_backward(x); return torch.sign(x)
    @staticmethod
    def backward(ctx, g): x,=ctx.saved_tensors; g=g.clone(); g[x.abs()>1]=0; return g

class _BinW(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w): return torch.sign(w)
    @staticmethod
    def backward(ctx, g): return g

bin_act = _BinAct.apply
bin_w   = _BinW.apply


class BinaryLinear(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.kaiming_uniform_(self.weight)
    def forward(self, x):
        return nn.functional.linear(x, bin_w(self.weight))


class BNN_MNIST(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1=BinaryLinear(784,512); self.bn1=nn.BatchNorm1d(512)
        self.fc2=BinaryLinear(512,512); self.bn2=nn.BatchNorm1d(512)
        self.fc3=BinaryLinear(512, 10); self.bn3=nn.BatchNorm1d(10)

    def forward(self, x):
        x = x.view(-1, 784)
        x = bin_act(x)
        x = bin_act(self.bn1(self.fc1(x)))
        x = bin_act(self.bn2(self.fc2(x)))
        return self.bn3(self.fc3(x))

    def get_binary_weights(self):
        with torch.no_grad():
            return {k: torch.sign(getattr(self,k).weight).cpu().numpy()
                    for k in ['fc1','fc2','fc3']}

    def get_bn_params(self):
        """
        Save ALL parameters needed to replicate  sign(BN(z))  in numpy:
            BN(z) = (z - mu) / sqrt(var + eps) * gamma + beta
        We save gamma, beta, mu, var, eps for each layer.
        """
        params = {}
        for name, bn in [('fc1',self.bn1),('fc2',self.bn2),('fc3',self.bn3)]:
            params[name] = dict(
                gamma = bn.weight.detach().cpu().numpy(),
                beta  = bn.bias.detach().cpu().numpy(),
                mu    = bn.running_mean.detach().cpu().numpy(),
                var   = bn.running_var.detach().cpu().numpy(),
                eps   = float(bn.eps)
            )
        return params


# ── training ─────────────────────────────────────────────────────────────────
def train_bnn(num_epochs=20, batch_size=128, lr=0.01):
    print("="*60)
    print("  Training Binarized Neural Network on MNIST")
    print("="*60)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}\n")

    tf    = transforms.Compose([transforms.ToTensor(),
                                 transforms.Normalize((0.1307,),(0.3081,))])
    tr_ds = datasets.MNIST('./data',train=True, download=True,transform=tf)
    te_ds = datasets.MNIST('./data',train=False,download=True,transform=tf)
    tr_ld = DataLoader(tr_ds,batch_size=batch_size,shuffle=True, num_workers=0)
    te_ld = DataLoader(te_ds,batch_size=batch_size,shuffle=False,num_workers=0)

    model     = BNN_MNIST().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    best_acc = 0.0
    os.makedirs('models', exist_ok=True)

    for epoch in range(1, num_epochs+1):
        model.train()
        tr_corr=tr_tot=0
        for x,y in tqdm(tr_ld,desc=f'Epoch {epoch:2d}/{num_epochs}',leave=False):
            x,y=x.to(device),y.to(device)
            optimizer.zero_grad()
            criterion(model(x),y).backward()
            optimizer.step()
            with torch.no_grad():
                tr_corr+=model(x).argmax(1).eq(y).sum().item(); tr_tot+=y.size(0)

        model.eval()
        te_corr=te_tot=0
        with torch.no_grad():
            for x,y in te_ld:
                x,y=x.to(device),y.to(device)
                te_corr+=model(x).argmax(1).eq(y).sum().item(); te_tot+=y.size(0)
        te_acc=100.*te_corr/te_tot
        print(f'  Epoch {epoch:2d}: train {100.*tr_corr/tr_tot:.2f}%  |  test {te_acc:.2f}%',end='')
        if te_acc>best_acc:
            best_acc=te_acc
            torch.save({'epoch':epoch,'model_state_dict':model.state_dict(),
                        'accuracy':te_acc},'models/bnn_mnist_best.pth')
            print('  ← best saved',end='')
        print(); scheduler.step()

    print(f'\n  Best test accuracy: {best_acc:.2f}%\n')
    ck=torch.load('models/bnn_mnist_best.pth',map_location=device)
    model.load_state_dict(ck['model_state_dict'])
    model.eval()   # ← CRITICAL: sets BN to use running stats
    return model


# ── numpy forward (exact replica of PyTorch BN) ──────────────────────────────
def numpy_apply_bn(z, gamma, beta, mu, var, eps):
    """Exact PyTorch BN:  (z-mu)/sqrt(var+eps)*gamma + beta"""
    return (z - mu) / np.sqrt(var + eps) * gamma + beta

def sign_np(x):
    s = np.sign(x); s[s==0]=1; return s

def numpy_bnn_accuracy(weights, bn_params, x_all, y_all):
    """Run full BNN in numpy. Uses complete BN formula, no threshold tricks."""
    x = sign_np(x_all)                          # binarise inputs
    for name in ['fc1','fc2','fc3']:
        W  = weights[name]                       # (out, in)
        bp = bn_params[name]
        z  = x @ W.T                            # (N, out)
        bn = numpy_apply_bn(z, bp['gamma'], bp['beta'],
                            bp['mu'], bp['var'], bp['eps'])
        x  = sign_np(bn) if name != "fc3" else bn   # KEY FIX: fc3 is soft
    return 100.*np.mean(np.argmax(x, axis=1) == y_all)


# ── entry point ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    model    = train_bnn(num_epochs=20)
    bin_w_np = model.get_binary_weights()
    bn_p     = model.get_bn_params()

    # save weights
    np.savez('models/bnn_weights.npz',
             fc1=bin_w_np['fc1'],fc2=bin_w_np['fc2'],fc3=bin_w_np['fc3'])

    # save ALL BN params
    np.savez('models/bn_params.npz',
             fc1_gamma=bn_p['fc1']['gamma'], fc1_beta=bn_p['fc1']['beta'],
             fc1_mu   =bn_p['fc1']['mu'],    fc1_var =bn_p['fc1']['var'],
             fc2_gamma=bn_p['fc2']['gamma'], fc2_beta=bn_p['fc2']['beta'],
             fc2_mu   =bn_p['fc2']['mu'],    fc2_var =bn_p['fc2']['var'],
             fc3_gamma=bn_p['fc3']['gamma'], fc3_beta=bn_p['fc3']['beta'],
             fc3_mu   =bn_p['fc3']['mu'],    fc3_var =bn_p['fc3']['var'],
             epsilon  =np.array(bn_p['fc1']['eps']))

    print("  Saved models/bnn_weights.npz  and  models/bn_params.npz")
    for n,w in bin_w_np.items():
        print(f"  {n}: {w.shape}  +1={int((w==1).sum())}  -1={int((w==-1).sum())}")

    # verify
    print("\nVerifying numpy forward-pass ...")
    tf = transforms.Compose([transforms.ToTensor(),
                              transforms.Normalize((0.1307,),(0.3081,))])
    te_ds  = datasets.MNIST('./data',train=False,transform=tf)
    loader = DataLoader(te_ds,batch_size=10000,shuffle=False)
    imgs,labs = next(iter(loader))
    x_np = imgs.numpy().reshape(-1,784)
    y_np = labs.numpy()

    acc = numpy_bnn_accuracy(bin_w_np, bn_p, x_np, y_np)
    print(f"  Numpy accuracy: {acc:.2f}%")
    if acc > 90:
        print("  ✓ Looks great! Run:  python test_security.py")
    else:
        print("  !! Still low. Run debug_bn.py to investigate.")
