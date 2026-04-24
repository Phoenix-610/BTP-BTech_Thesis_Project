"""
Repetition-3 Fuzzy Extractor — Full BNN Integration Test
Usage:
  cd 05_fuzzy_extractor_rep3
  python run_full_integration.py
"""
import sys, os, time, hashlib
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from shared.bnn_inference_engine import (
    accuracy, numpy_bnn_forward, evaluate_legitimate_user,
    evaluate_security_method, load_weights_and_bn, load_test_data,
    ReRAMCrossbarBNN, LAYER_NAMES
)
from shared.puf_noisy import NoisyPUFKeyManager, compute_bit_error_rate

LAYER_DEFS = {'fc1':(512,784),'fc2':(512,512),'fc3':(10,512)}
def kl(method, layer):
    o,i = LAYER_DEFS[layer]
    return {'row_inversion':i,'column_inversion':o,'swapping':o//2}[method]

SECURITY_METHODS = ['row_inversion','column_inversion','swapping']
BER_LEVELS       = [0.0,0.05,0.10,0.15,0.18,0.20]
NUM_TRIALS       = 5
REPS             = 3   # Repetition factor
THRESHOLD        = 2   # majority vote threshold (>=2 out of 3)

def fe_enroll(golden, layer_id):
    seed   = abs(hash(f'rep{REPS}_{layer_id}')) % (2**31)
    enc    = np.repeat(golden, REPS).astype(np.int32)
    mask   = np.random.RandomState(seed).randint(0,2,len(enc),dtype=np.int32)
    helper = (enc ^ mask).astype(np.int32)
    hsh    = hashlib.sha256(golden.tobytes()).hexdigest()
    return {'helper':helper,'seed':seed,'hash':hsh}

def fe_reconstruct(noisy, state, layer_id):
    helper = state['helper']; seed = state['seed']; hsh = state['hash']
    enc_n  = np.repeat(noisy, REPS).astype(np.int32)
    mask   = np.random.RandomState(seed).randint(0,2,len(enc_n),dtype=np.int32)
    ref    = helper ^ mask
    corr   = enc_n ^ (enc_n ^ ref)
    blocks = corr.reshape(-1, REPS)
    rec    = (blocks.sum(1) >= THRESHOLD).astype(np.int32)
    ok     = hashlib.sha256(rec.tobytes()).hexdigest() == hsh
    return rec, ok

def storage_bits(key_lengths):
    total = 0
    per = {}
    for l,v in key_lengths.items():
        b = REPS*v*2 + 256
        per[l]=b; total+=b
    per['total']=total
    return per

def run_ber_sweep(weights, bn_params, x_all, y_all, method):
    print(f"\n  [{method.replace('_',' ').title()}]")
    key_lengths = {l:kl(method,l) for l in LAYER_NAMES}
    results = {}
    for ber in BER_LEVELS:
        accs, recs = [], []
        for trial in range(NUM_TRIALS):
            puf = NoisyPUFKeyManager(seed=trial*997+42)
            golden, recovered, states = {},{},{}
            for layer in LAYER_NAMES:
                g = puf.enroll(f'{method}_{layer}_{trial}', key_lengths[layer])
                n = puf.reconstruct(f'{method}_{layer}_{trial}', key_lengths[layer], ber)
                st = fe_enroll(g, layer)
                r, ok = fe_reconstruct(n, st, layer)
                golden[layer]=g; recovered[layer]=r; recs.append(ok)
            acc = evaluate_legitimate_user(x_all,y_all,weights,bn_params,
                                           method,golden,recovered)
            accs.append(acc)
        avg = float(np.mean(accs))
        rec_r = float(np.mean(recs))
        results[ber] = {'accuracy':avg,'recovery_rate':rec_r}
        s = '✓' if avg>=90 else ('~' if avg>=50 else '✗')
        print(f"    BER={ber:.0%}  {s}  acc={avg:.2f}%  recovery={rec_r:.0%}")
    return results

def run_standalone_test():
    print("\n  Standalone Rep-3 correctness test:")
    puf = NoisyPUFKeyManager(seed=1)
    for ber in [0.0,0.05,0.10,0.15,0.20,0.25,0.33]:
        gk = puf.enroll('standalone',784)
        st = fe_enroll(gk,'standalone')
        noisy = puf.reconstruct('standalone',784,ber)
        rec, ok = fe_reconstruct(noisy,st,'standalone')
        n_err = int(np.sum(gk!=noisy))
        n_res = int(np.sum(rec!=gk))
        print(f"    BER={ber:.0%}  {'✓ PASS' if ok else '✗ FAIL'}  "
              f"input_errors={n_err}  residual={n_res}")

def plot_results(all_results, base_acc, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    colors = {'row_inversion':'#1F77B4','column_inversion':'#FF7F0E','swapping':'#2CA02C'}
    fig, axes = plt.subplots(1,3,figsize=(18,5),sharey=True)
    fig.suptitle(f'Repetition-{REPS} Fuzzy Extractor\nBNN Accuracy vs PUF BER',
                 fontsize=13,fontweight='bold')
    for ax,method in zip(axes,SECURITY_METHODS):
        res  = all_results[method]
        bers = sorted(res.keys())
        accs = [res[b]['accuracy'] for b in bers]
        recs = [res[b]['recovery_rate']*100 for b in bers]
        ax.plot([b*100 for b in bers], accs, color=colors[method],
                marker='o',linewidth=2.5,markersize=8,label='BNN Accuracy')
        ax.plot([b*100 for b in bers], recs, color=colors[method],
                marker='s',linewidth=1.5,markersize=6,linestyle='--',
                alpha=0.7,label='Recovery Rate %')
        ax.axhline(base_acc,color='green',linestyle=':',linewidth=1.5,
                   label=f'Baseline ({base_acc:.1f}%)')
        ax.axhline(10,color='red',linestyle='--',linewidth=1,label='Random')
        ax.set_xlabel('Bit Error Rate (%)'); ax.set_ylabel('Accuracy / Recovery (%)')
        ax.set_title(method.replace('_',' ').title(),fontsize=11,fontweight='bold')
        ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.set_ylim(0,105)
    plt.tight_layout()
    p = os.path.join(save_dir,'rep3_integration_results.png')
    plt.savefig(p,dpi=200,bbox_inches='tight'); plt.close()
    print(f"\n  Saved: {p}")

def main():
    print("="*65)
    print(f"  Repetition-{REPS} Fuzzy Extractor — Full BNN Integration Test")
    print("="*65)
    models_dir = os.path.join(os.path.dirname(__file__),'..','01_paper_implementation','models')
    data_dir   = os.path.join(os.path.dirname(__file__),'..','01_paper_implementation','data')
    try:
        x_all,y_all = load_test_data(data_dir)
        weights,bn_p = load_weights_and_bn(models_dir)
    except Exception as e:
        print(f"  ERROR: {e}\n  Run: cd 01_paper_implementation && python train_bnn.py")
        sys.exit(1)
    base = accuracy(numpy_bnn_forward(x_all,weights,bn_p),y_all)
    print(f"  Baseline: {base:.2f}%")
    kl_ri = {l:kl('row_inversion',l) for l in LAYER_NAMES}
    st = storage_bits(kl_ri)
    print(f"\n  Storage (row inversion): {st['total']:,} bits ({st['total']/1000:.2f} Kbits)")
    E_NVM=10e-12; E_XOR=0.1e-12; CLK=1e9
    total_kl=sum(kl_ri.values())
    nvm=total_kl*REPS*2; xop=total_kl*REPS*2
    energy=(nvm*E_NVM+xop*E_XOR)*1e6; cyc=nvm+xop
    print(f"  Energy: {energy:.4f} µJ  |  Cycles: {cyc:,}  |  Time: {cyc/CLK*1e6:.2f} µs")
    run_standalone_test()
    puf=NoisyPUFKeyManager(seed=999)
    print("\n  Attacker evaluation:")
    for method in SECURITY_METHODS:
        keys={l:puf.enroll(f'att_{method}_{l}',kl(method,l)) for l in LAYER_NAMES}
        att=evaluate_security_method(x_all,y_all,weights,bn_p,method,keys)
        print(f"    {method:<22}  attacker acc = {att:.2f}%")
    print(f"\nRunning BER sweep ({NUM_TRIALS} trials per point) ...")
    t0=time.time()
    all_results={}
    for method in SECURITY_METHODS:
        all_results[method] = run_ber_sweep(weights,bn_p,x_all,y_all,method)
    print(f"\n  Completed in {time.time()-t0:.1f}s")
    os.makedirs('results',exist_ok=True)
    plot_results(all_results,base,'results')
    print("\n  Done! Check results/ for plots.")

if __name__=='__main__':
    main()
