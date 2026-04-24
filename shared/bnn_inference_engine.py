"""
BNN Inference Engine with Full ReRAM Hardware Simulation
=========================================================
Weight convention (from train_bnn.py / PyTorch):
  weights['fc1'].shape = (512, 784)   out_features x in_features
  weights['fc2'].shape = (512, 512)
  weights['fc3'].shape = (10,  512)

ReRAM Crossbar physical convention:
  Rows = input  features (word lines, driven by input voltages V_j)
  Cols = output neurons  (bit lines,  output currents I_k summed)

  crossbar weight W_xbar = weights.T  (in_features x out_features)
  FC1 crossbar: 784 rows x 512 cols
  FC2 crossbar: 512 rows x 512 cols
  FC3 crossbar: 512 rows x 10  cols

Security transforms key lengths:
  Row Inversion    -> key acts on rows of crossbar = input features  -> len = in_features
  Column Inversion -> key acts on cols of crossbar = output neurons  -> len = out_features
  Swapping         -> swaps adjacent output-col pairs                -> len = out_features//2
"""

import numpy as np
import os

LAYER_DEFS = {           # (out_features, in_features)  matches numpy weight shape
    'fc1': (512, 784),
    'fc2': (512, 512),
    'fc3': (10,  512),
}
LAYER_NAMES = ['fc1', 'fc2', 'fc3']
BINARIZE    = {'fc1': True, 'fc2': True, 'fc3': False}


# ─── Numpy helpers ───────────────────────────────────────────────────────────

def sign_np(x: np.ndarray) -> np.ndarray:
    s = np.sign(x); s[s == 0] = 1; return s

def _bn(z, bp, binarize=True):
    out = (z - bp['mu']) / np.sqrt(bp['var'] + bp['eps']) * bp['gamma'] + bp['beta']
    return sign_np(out) if binarize else out

def accuracy(logits, y):
    return 100.0 * np.mean(np.argmax(logits, axis=1) == y)

def numpy_bnn_forward(x_batch, weights, bn_params):
    """Fast numpy BNN forward pass (equivalent to crossbar, no device noise)."""
    x = sign_np(x_batch)
    for name in LAYER_NAMES:
        z = x @ weights[name].T        # W is (out,in), so W.T is (in,out)
        x = _bn(z, bn_params[name], BINARIZE[name])
    return x


# ═════════════════════════════════════════════════════════════════════════════
# RERAM HARDWARE
# ═════════════════════════════════════════════════════════════════════════════

class ReRAMCrossbar:
    """
    Vectorised analog crossbar array.

    Differential-pair encoding:
        weight = +1  ->  G_pos = G_LRS, G_neg = G_HRS
        weight = -1  ->  G_pos = G_HRS, G_neg = G_LRS

    Analog MVM:
        voltages[j] = V_READ if X_j==+1 else 0
        output[k]   = sum_j voltages[j] * (G_pos[j,k] - G_neg[j,k])

    NOTE: weight_matrix passed here must be shape (rows, cols) = (in_f, out_f)
          i.e. the TRANSPOSE of the numpy (out,in) weight matrix.
    """
    V_READ        = 0.2       # read voltage [V]
    R_LRS_NOM     = 1e3       # nominal LRS resistance [Ohm]
    R_HRS_NOM     = 1e5       # nominal HRS resistance
    R_LRS_SIGMA   = 0.05      # log-normal sigma for LRS
    R_HRS_SIGMA   = 0.08

    def __init__(self, rows: int, cols: int, variability: float = 0.05):
        self.rows = rows   # = in_features
        self.cols = cols   # = out_features
        self.variability = variability
        self._G_pos = None
        self._G_neg = None

    def program_weights(self, W_xbar: np.ndarray):
        """
        Program from crossbar weight matrix.

        Args:
            W_xbar: shape (rows, cols) = (in_features, out_features), values in {+1,-1}
                    This is weights[layer].T in numpy convention.
        """
        assert W_xbar.shape == (self.rows, self.cols), (
            f"Crossbar expects ({self.rows} rows x {self.cols} cols) "
            f"but got {W_xbar.shape}. "
            f"Pass weights[layer].T (the transpose of numpy weight matrix)."
        )
        assert set(np.unique(W_xbar.astype(int))).issubset({-1, 1}), \
            f"Weights must be binary +1/-1, got: {np.unique(W_xbar)}"

        # Use a deterministic seed based on weight content for reproducibility
        seed = int(np.sum(np.abs(W_xbar)) + self.rows * 1000 + self.cols) % (2**31)
        rng  = np.random.RandomState(seed)

        # Log-normal resistance variability
        scale_lrs = self.R_LRS_SIGMA * self.variability / 0.05
        scale_hrs = self.R_HRS_SIGMA * self.variability / 0.05

        R_lrs = self.R_LRS_NOM * np.exp(rng.normal(0, scale_lrs, (self.rows, self.cols)))
        R_hrs = self.R_HRS_NOM * np.exp(rng.normal(0, scale_hrs, (self.rows, self.cols)))

        is_plus1 = (W_xbar == 1)
        self._G_pos = np.where(is_plus1, 1.0/R_lrs, 1.0/R_hrs)   # (rows, cols)
        self._G_neg = np.where(is_plus1, 1.0/R_hrs, 1.0/R_lrs)

    def mvm(self, x_batch: np.ndarray) -> np.ndarray:
        """
        Analog MVM for a batch using bipolar ±V_READ driving.

        Binary BNN inputs ±1 drive word-lines with +V_READ (+1) or -V_READ (-1).
        This correctly handles both polarities, matching numpy x @ W.T.

        Args:
            x_batch: shape (N, rows) binary +/-1
        Returns:
            shape (N, cols)  proportional to x @ W.T (i.e. W_numpy @ x per sample)
        """
        assert self._G_pos is not None, "Call program_weights() first"
        # Bipolar driving: +1 -> +V_READ, -1 -> -V_READ
        V = x_batch.astype(float) * self.V_READ         # (N, rows)
        return V @ (self._G_pos - self._G_neg)          # (N, cols)

    def read_back(self) -> np.ndarray:
        """Read logical weights (+/-1) from conductance states (attacker model)."""
        return np.where(self._G_pos > self._G_neg, 1.0, -1.0)


class ReRAMBNNLayer:
    """
    One BNN layer backed by a ReRAM crossbar.
    Accepts numpy weight matrices in (out_f, in_f) convention and transposes internally.
    """
    def __init__(self, out_f, in_f, bn_params, variability=0.05, binarize=True):
        self.out_f    = out_f
        self.in_f     = in_f
        self.bn       = {k: np.asarray(v).copy() for k, v in bn_params.items()}
        self.binarize = binarize
        self.xbar     = ReRAMCrossbar(in_f, out_f, variability)   # rows=in, cols=out

    def program(self, W_numpy: np.ndarray):
        """
        Args:
            W_numpy: shape (out_f, in_f) — numpy/PyTorch convention
        """
        assert W_numpy.shape == (self.out_f, self.in_f), \
            f"Expected ({self.out_f},{self.in_f}), got {W_numpy.shape}"
        self.xbar.program_weights(W_numpy.T)   # transpose to (in_f, out_f)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: (N, in_f) -> (N, out_f)"""
        z_hw = self.xbar.mvm(x)
        # Rescale from hardware current domain to integer-sum domain.
        # The crossbar outputs z_hw = x @ (G_pos - G_neg) * V_READ
        # where G_diff_unit = 1/R_LRS - 1/R_HRS ≈ 1/R_LRS (since R_HRS >> R_LRS)
        # The BN running stats (mu, var) were computed on z_np = x @ W.T (integer sums)
        # Ratio: z_np / z_hw = 1 / (V_READ * (1/R_LRS - 1/R_HRS))
        V_READ      = self.xbar.V_READ          # 0.2 V
        G_diff_unit = (1.0/self.xbar.R_LRS_NOM  # 1/1000
                     - 1.0/self.xbar.R_HRS_NOM) # 1/100000
        scale = V_READ * G_diff_unit             # ≈ 0.000198
        z = z_hw / scale                         # now in same domain as numpy z
        out = (z - self.bn['mu']) / np.sqrt(self.bn['var'] + self.bn['eps']) \
              * self.bn['gamma'] + self.bn['beta']
        return sign_np(out) if self.binarize else out


class ReRAMCrossbarBNN:
    """
    Full 3-layer BNN with ReRAM crossbar hardware simulation.

    All three security transforms from Rajendran et al. 2025 are implemented:
      - Row Inversion    (Eq. 3/4)
      - Column Inversion (Eq. 5/7/8)
      - Swapping         (Eq. 9/10)
    """

    def __init__(self, variability: float = 0.05):
        self.variability = variability
        self.layers: dict = {}
        self._W_golden  = {}    # original trained weights
        self._bn_golden = {}    # original BN params
        self._W_current = {}    # currently programmed (may be W*)
        self._bn_current = {}

    # ── Load / Set ────────────────────────────────────────────────────────────

    def set_weights(self, weights: dict, bn_params: dict):
        """Set weights directly from dicts and program crossbars."""
        self._W_golden   = {k: v.copy() for k, v in weights.items()}
        self._bn_golden  = {k: {p: v.copy() if isinstance(v, np.ndarray) else v
                                for p, v in bp.items()}
                            for k, bp in bn_params.items()}
        self._program(self._W_golden, self._bn_golden)

    def load_from_npz(self, wpath, bpath):
        W, B = np.load(wpath), np.load(bpath)
        eps  = float(B['epsilon'])
        weights   = {k: W[k] for k in LAYER_NAMES}
        bn_params = {l: dict(gamma=B[f'{l}_gamma'].copy(),
                             beta =B[f'{l}_beta'].copy(),
                             mu   =B[f'{l}_mu'].copy(),
                             var  =B[f'{l}_var'].copy(),
                             eps  =eps)
                     for l in LAYER_NAMES}
        self.set_weights(weights, bn_params)
        print("[BNN] Crossbars programmed:")
        for n, w in weights.items():
            print(f"      {n}: numpy {w.shape} -> crossbar {w.shape[1]}x{w.shape[0]}")

    def _program(self, weights: dict, bn_params: dict):
        """(Re)program all layers. weights in numpy (out,in) convention."""
        self._W_current  = {k: v.copy() for k, v in weights.items()}
        self._bn_current = {k: {p: v.copy() if isinstance(v, np.ndarray) else v
                                for p, v in bp.items()}
                            for k, bp in bn_params.items()}
        for name in LAYER_NAMES:
            out_f, in_f = LAYER_DEFS[name]
            binarize    = BINARIZE[name]
            layer = ReRAMBNNLayer(out_f, in_f, bn_params[name], self.variability, binarize)
            layer.program(weights[name])
            self.layers[name] = layer

    # ── Standard Inference ────────────────────────────────────────────────────

    def inference(self, x: np.ndarray) -> np.ndarray:
        """Run through crossbars as currently programmed. Shape: (N,784)->(N,10)."""
        h = sign_np(x)
        for name in LAYER_NAMES:
            h = self.layers[name].forward(h)
        return h

    # ── Row Inversion ─────────────────────────────────────────────────────────

    def apply_row_inversion(self, puf_keys: dict):
        """
        Eq. 3:  W*[:, j] = -W[:, j]  if R_j = 1   (numpy: column j of W)
                (= crossbar row j flipped)
        """
        W_star = {}
        for name in LAYER_NAMES:
            W = self._W_golden[name].copy()
            k = puf_keys.get(name)
            if k is not None:
                W[:, k == 1] *= -1     # flip columns of W (= rows of crossbar)
            W_star[name] = W
        self._program(W_star, self._bn_golden)

    def inference_row_inversion(self, x: np.ndarray, puf_keys: dict) -> np.ndarray:
        """Eq. 4:  X*[j] = -X[j] if R_j = 1  (flip input features, then MVM)."""
        h = sign_np(x)
        for name in LAYER_NAMES:
            k = puf_keys.get(name)
            if k is not None:
                h[:, k == 1] *= -1
            h = self.layers[name].forward(h)
        return h

    # ── Column Inversion ──────────────────────────────────────────────────────

    def apply_column_inversion(self, puf_keys: dict):
        """
        Column Inversion (Eq. 5): W*[k, :] = -W[k, :]  if R_k = 1
        (= flipping col k of crossbar = row k of numpy weight matrix)

        Exact BN compensation for flipped neurons:
          mu*_k  = -mu_k    negated running mean
          beta*_k = -beta_k  negated BN bias
        This ensures: -BN*(-z_k) = BN(z_k) exactly for all z.
        Combined with output XOR at inference (Eq. 8) gives perfect recovery.

        Attacker model: attacker reads W*/BN* from crossbar but cannot apply
        the output XOR correction → sees scrambled outputs.

        Args:
            puf_keys: {layer: binary array of length out_features}
        """
        W_star  = {}
        bn_star = {}
        for name in LAYER_NAMES:
            W  = self._W_golden[name].copy()
            bp = {p: v.copy() if isinstance(v, np.ndarray) else v
                  for p, v in self._bn_golden[name].items()}
            k  = puf_keys.get(name)
            if k is not None:
                flip = (k == 1)
                W[flip, :] *= -1          # flip rows of W (= cols of crossbar)
                bp['mu'][flip]   *= -1    # exact BN compensation
                bp['beta'][flip] *= -1
            W_star[name]  = W
            bn_star[name] = bp
        self._program(W_star, bn_star)

    def inference_column_inversion(self, x: np.ndarray, puf_keys: dict) -> np.ndarray:
        """Eq. 8:  y_k = -y*_k if R_k = 1  (XOR output bits)."""
        h = sign_np(x)
        for name in LAYER_NAMES:
            h = self.layers[name].forward(h)
            k = puf_keys.get(name)
            if k is not None:
                h[:, k == 1] *= -1
        return h

    # ── Swapping ──────────────────────────────────────────────────────────────

    def apply_swapping(self, puf_keys: dict):
        """Eq. 9/10:  swap adjacent output-neuron pairs based on PUF bit."""
        W_star  = {}
        bn_star = {}
        for name in LAYER_NAMES:
            W  = self._W_golden[name].copy()
            bp = {p: v.copy() if isinstance(v, np.ndarray) else v
                  for p, v in self._bn_golden[name].items()}
            k  = puf_keys.get(name)
            if k is not None:
                for i in range(0, W.shape[0] - 1, 2):
                    ki = i // 2
                    if ki < len(k) and k[ki] == 1:
                        W[[i, i+1], :] = W[[i+1, i], :]
                        for arr in ('gamma','beta','mu','var'):
                            bp[arr][[i, i+1]] = bp[arr][[i+1, i]]
            W_star[name]  = W
            bn_star[name] = bp
        self._program(W_star, bn_star)

    def inference_swapping(self, x: np.ndarray, puf_keys: dict) -> np.ndarray:
        """Un-swap output pairs using recovered PUF key."""
        h = sign_np(x)
        for name in LAYER_NAMES:
            h = self.layers[name].forward(h)
            k = puf_keys.get(name)
            if k is not None:
                for i in range(0, h.shape[1] - 1, 2):
                    ki = i // 2
                    if ki < len(k) and k[ki] == 1:
                        h[:, [i, i+1]] = h[:, [i+1, i]]
        return h

    # ── Key-length helper ─────────────────────────────────────────────────────

    @staticmethod
    def key_length(method: str, layer: str) -> int:
        out_f, in_f = LAYER_DEFS[layer]
        return {'row_inversion': in_f, 'column_inversion': out_f,
                'swapping': out_f // 2}[method]


# ═════════════════════════════════════════════════════════════════════════════
# SECURITY EVALUATION WRAPPERS (fast numpy, same maths as crossbar)
# ═════════════════════════════════════════════════════════════════════════════

def evaluate_security_method(x_all, y_all, weights, bn_params, method, keys):
    """Attacker accuracy — has W* but no key for correction. Should be ~10%."""
    if method == 'row_inversion':
        W_star = {}
        for name in LAYER_NAMES:
            W = weights[name].copy(); k = keys.get(name)
            if k is not None: W[:, k==1] *= -1
            W_star[name] = W
        return accuracy(numpy_bnn_forward(x_all, W_star, bn_params), y_all)

    elif method == 'column_inversion':
        # Attacker model (matching test_security.py / paper):
        # Attacker reads W* from crossbar, runs inference, gets flipped outputs
        # but cannot apply XOR correction (no key).
        # Mathematically equivalent to: run clean inference + flip outputs per layer.
        # (W* inference with BN compensation = clean inference with output flip)
        x = sign_np(x_all)
        for name in LAYER_NAMES:
            z = x @ weights[name].T
            x = _bn(z, bn_params[name], BINARIZE[name])
            k = keys.get(name)
            if k is not None:
                x[:, k == 1] *= -1   # attacker sees flipped outputs, no correction
        return accuracy(x, y_all)

    elif method == 'swapping':
        W_star, bn_star = {}, {}
        for name in LAYER_NAMES:
            W  = weights[name].copy()
            bp = {p: v.copy() if isinstance(v,np.ndarray) else v
                  for p,v in bn_params[name].items()}
            k  = keys.get(name)
            if k is not None:
                for i in range(0, W.shape[0]-1, 2):
                    ki=i//2
                    if ki<len(k) and k[ki]==1:
                        W[[i,i+1],:]=W[[i+1,i],:]
                        for arr in('gamma','beta','mu','var'):
                            bp[arr][[i,i+1]]=bp[arr][[i+1,i]]
            W_star[name]=W; bn_star[name]=bp
        x=sign_np(x_all)
        for name in LAYER_NAMES:
            z=x@W_star[name].T; x=_bn(z,bn_star[name],BINARIZE[name])
        return accuracy(x,y_all)
    raise ValueError(method)


def evaluate_legitimate_user(x_all, y_all, weights, bn_params,
                              method, golden_keys, noisy_keys):
    """Legitimate user accuracy — uses golden key at enrollment, noisy key at inference."""
    if method == 'row_inversion':
        W_star = {}
        for name in LAYER_NAMES:
            W=weights[name].copy(); g=golden_keys.get(name)
            if g is not None: W[:,g==1]*=-1
            W_star[name]=W
        x=sign_np(x_all)
        for name in LAYER_NAMES:
            n=noisy_keys.get(name)
            if n is not None: x[:,n==1]*=-1
            z=x@W_star[name].T; x=_bn(z,bn_params[name],BINARIZE[name])
        return accuracy(x,y_all)

    elif method == 'column_inversion':
        # Legitimate user with exact BN compensation:
        # Build W_star (flipped rows) + bn_star (mu*=-mu, beta*=-beta)
        # Forward through W*/BN*, then apply output XOR with recovered key.
        # At BER=0: XOR exactly cancels the inversion -> original output.
        W_star, bn_star = {}, {}
        for name in LAYER_NAMES:
            W  = weights[name].copy()
            bp = {p: v.copy() if isinstance(v, np.ndarray) else v
                  for p, v in bn_params[name].items()}
            g  = golden_keys.get(name)
            if g is not None:
                flip = (g == 1)
                W[flip, :] *= -1
                bp['mu'][flip]   *= -1    # exact BN compensation
                bp['beta'][flip] *= -1
            W_star[name]  = W
            bn_star[name] = bp
        x = sign_np(x_all)
        for name in LAYER_NAMES:
            z = x @ W_star[name].T
            x = _bn(z, bn_star[name], BINARIZE[name])
            n = noisy_keys.get(name)
            if n is not None:
                x[:, n == 1] *= -1     # undo with recovered key
        return accuracy(x, y_all)

    elif method == 'swapping':
        W_star,bn_star={},{}
        for name in LAYER_NAMES:
            W=weights[name].copy()
            bp={p:v.copy() if isinstance(v,np.ndarray) else v
                for p,v in bn_params[name].items()}
            g=golden_keys.get(name)
            if g is not None:
                for i in range(0,W.shape[0]-1,2):
                    ki=i//2
                    if ki<len(g) and g[ki]==1:
                        W[[i,i+1],:]=W[[i+1,i],:]
                        for arr in('gamma','beta','mu','var'):
                            bp[arr][[i,i+1]]=bp[arr][[i+1,i]]
            W_star[name]=W; bn_star[name]=bp
        x=sign_np(x_all)
        for name in LAYER_NAMES:
            z=x@W_star[name].T; x=_bn(z,bn_star[name],BINARIZE[name])
            n=noisy_keys.get(name)
            if n is not None:
                for i in range(0,x.shape[1]-1,2):
                    ki=i//2
                    if ki<len(n) and n[ki]==1:
                        x[:,[i,i+1]]=x[:,[i+1,i]]
        return accuracy(x,y_all)
    raise ValueError(method)


# ═════════════════════════════════════════════════════════════════════════════
# FILE LOADERS
# ═════════════════════════════════════════════════════════════════════════════

def load_test_data(data_root=None):
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader
    roots = [data_root] if data_root else []
    roots += ['./data','../data',
              os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','01_paper_implementation','data')]
    tf = transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.1307,),(0.3081,))])
    for root in roots:
        if root is None: continue
        try:
            ds=datasets.MNIST(root,train=False,download=True,transform=tf)
            ld=DataLoader(ds,batch_size=10000,shuffle=False)
            imgs,labs=next(iter(ld))
            return imgs.numpy().reshape(-1,784), labs.numpy()
        except: continue
    raise RuntimeError("Cannot load MNIST. Run train_bnn.py first.")


def load_weights_and_bn(models_dir=None):
    candidates = [models_dir] if models_dir else []
    candidates += ['./models','../models',
                   os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','01_paper_implementation','models')]
    for d in candidates:
        if d is None: continue
        wp=os.path.join(d,'bnn_weights.npz'); bp=os.path.join(d,'bn_params.npz')
        if os.path.exists(wp) and os.path.exists(bp):
            W=np.load(wp); B=np.load(bp); eps=float(B['epsilon'])
            weights={k:W[k] for k in LAYER_NAMES}
            bn_params={l:dict(gamma=B[f'{l}_gamma'].copy(),beta=B[f'{l}_beta'].copy(),
                              mu=B[f'{l}_mu'].copy(),var=B[f'{l}_var'].copy(),eps=eps)
                       for l in LAYER_NAMES}
            print(f"[Engine] Loaded weights from: {os.path.abspath(d)}")
            return weights, bn_params
    raise FileNotFoundError("Cannot find models. Run: cd 01_paper_implementation && python train_bnn.py")
