"""
2D Crossbar Syndrome Fuzzy Extractor — Full BNN Integration Test
================================================================
Reshapes key into 2D matrix, uses row+col parity for error detection.
Corrects single isolated errors (at row/col intersection).
Note: limited to ~1% BER; meant for low-noise environments.

Usage:
  cd 08_fuzzy_extractor_2d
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
BER_LEVELS       = [0.0,0.01,0.02,0.05,0.08,0.10]   # low BER range for 2D
NUM_TRIALS       = 5


def fe_enroll(golden, layer_id):
    n    = len(golden)
    side = int(np.ceil(np.sqrt(n)))
    pg   = np.pad(golden,(0,side*side-n))
    Mg   = pg.reshape(side,side)
    row_par = np.bitwise_xor.reduce(Mg,axis=1)   # (side,)
    col_par = np.bitwise_xor.reduce(Mg,axis=0)   # (side,)
    # Store: original key + row parities + col parities
    stored = np.concatenate([pg, row_par, col_par])
    seed   = abs(hash(f'2d_{layer_id}')) % (2**31)
    mask   = np.random.RandomState(seed).randint(0,2,len(stored),dtype=np.int32)
    helper = (stored.astype(np.int32) ^ mask).astype(np.int32)
    hsh    = hashlib.sha256(golden.tobytes()).hexdigest()
    return {'helper':helper,'seed':seed,'hash':hsh,'n':n,'side':side}

def fe_reconstruct(noisy, state, layer_id):
    n=state['n']; side=state['side']
    seed=state['seed']; helper=state['helper']; hsh=state['hash']
    mask = np.random.RandomState(seed).randint(0,2,len(helper),dtype=np.int32)
    stored = (helper ^ mask).astype(np.int32)
    pg_orig    = stored[:side*side]
    row_par_g  = stored[side*side:side*side+side]
    col_par_g  = stored[side*side+side:side*side+2*side]
    # Noisy key padded to square
    pn   = np.pad(noisy,(0,side*side-n))
    Mn   = pn.reshape(side,side)
    row_par_n = np.bitwise_xor.reduce(Mn,axis=1)
    col_par_n = np.bitwise_xor.reduce(Mn,axis=0)
    # Syndromes: 1 = mismatch
    row_syn = row_par_g ^ row_par_n
    col_syn = col_par_g ^ col_par_n
    err_rows = np.where(row_syn==1)[0]
    err_cols = np.where(col_syn==1)[0]
    M = Mn.copy()
    corrected = 0
    if len(err_rows)==1 and len(err_cols)==1:
        M[err_rows[0],err_cols[0]] ^= 1   # correct single-bit error
        corrected = 1
    rec = M.flatten()[:n].astype(np.int32)
    ok  = hashlib.sha256(rec.tobytes()).hexdigest() == hsh
    return rec, ok, corrected

def storage_bits(key_lengths):
    total, per = 0, {}
    for l,v in key_lengths.items():
        side = int(np.ceil(v**0.5))
        b    = (side*side + side + side) * 2 + 256
        per[l]=b; total+=b
    per['total']=total
    return per

def run_ber_sweep(weights, bn_params, x_all, y_all, method):
    print(f"\n  [{method.replace('_',' ').title()}]")
    key_lengths={l:kl(method,l) for l in LAYER_NAMES}
    results={}
    for ber in BER_LEVELS:
        accs, recs, corrs = [], [], []
        for trial in range(NUM_TRIALS):
            puf=NoisyPUFKeyManager(seed=trial*997+42)
            golden, recovered = {}, {}
            for layer in LAYER_NAMES:
                g = puf.enroll(f'{method}_{layer}_{trial}',key_lengths[layer])
                n = puf.reconstruct(f'{method}_{layer}_{trial}',key_lengths[layer],ber)
                st= fe_enroll(g,layer)
                r, ok, corr = fe_reconstruct(n,st,layer)
                golden[layer]=g; recovered[layer]=r; recs.append(ok); corrs.append(corr)
            acc=evaluate_legitimate_user(x_all,y_all,weights,bn_params,
                                         method,golden,recovered)
            accs.append(acc)
        avg=float(np.mean(accs)); rec_r=float(np.mean(recs)); corr_r=float(np.mean(corrs))
        results[ber]={'accuracy':avg,'recovery_rate':rec_r,'correction_rate':corr_r}
        s='✓' if avg>=90 else ('~' if avg>=50 else '✗')
        print(f"    BER={ber:.0%}  {s}  acc={avg:.2f}%  "
              f"recovery={rec_r:.0%}  corrected={corr_r:.0%}")
    return results

def run_standalone_test():
    print("\n  Standalone 2D FE correctness test:")
    puf=NoisyPUFKeyManager(seed=1)
    for ber in [0.0,0.005,0.01,0.02,0.05]:
        gk=puf.enroll('2d_test',784)
        st=fe_enroll(gk,'2d_test')
        noisy=puf.reconstruct('2d_test',784,ber)
        rec,ok,corr=fe_reconstruct(noisy,st,'2d_test')
        n_err=int(np.sum(gk!=noisy)); n_res=int(np.sum(rec!=gk))
        print(f"    BER={ber:.1%}  {'✓ PASS' if ok else '✗ FAIL'}  "
              f"errors={n_err}  corrected={'yes' if corr else 'no'}  residual={n_res}")

def plot_results(all_results, base_acc, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    colors={'row_inversion':'#1F77B4','column_inversion':'#FF7F0E','swapping':'#2CA02C'}
    fig,axes=plt.subplots(1,3,figsize=(18,5),sharey=True)
    fig.suptitle('2D Crossbar Syndrome Fuzzy Extractor\nBNN Accuracy vs PUF BER (Low BER Range)',
                 fontsize=13,fontweight='bold')
    for ax,method in zip(axes,SECURITY_METHODS):
        res=all_results[method]; bers=sorted(res.keys())
        accs=[res[b]['accuracy'] for b in bers]
        recs=[res[b]['recovery_rate']*100 for b in bers]
        ax.plot([b*100 for b in bers],accs,color=colors[method],
                marker='o',linewidth=2.5,markersize=8,label='BNN Accuracy')
        ax.plot([b*100 for b in bers],recs,color=colors[method],
                marker='s',linewidth=1.5,markersize=6,linestyle='--',
                alpha=0.7,label='Recovery Rate %')
        ax.axhline(base_acc,color='green',linestyle=':',linewidth=1.5,
                   label=f'Baseline ({base_acc:.1f}%)')
        ax.axhline(10,color='red',linestyle='--',linewidth=1,label='Random')
        ax.set_xlabel('Bit Error Rate (%)'); ax.set_ylabel('Accuracy / Recovery (%)')
        ax.set_title(method.replace('_',' ').title(),fontsize=11,fontweight='bold')
        ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.set_ylim(0,105)
    plt.tight_layout()
    p=os.path.join(save_dir,'2d_crossbar_integration_results.png')
    plt.savefig(p,dpi=200,bbox_inches='tight'); plt.close()
    print(f"\n  Saved: {p}")

def main():
    print("="*65)
    print("  2D Crossbar Syndrome Fuzzy Extractor — Integration Test")
    print("  Note: designed for low BER (<2%). For high BER use Rep-3/5 or BCH.")
    print("="*65)
    models_dir=os.path.join(os.path.dirname(__file__),'..','01_paper_implementation','models')
    data_dir  =os.path.join(os.path.dirname(__file__),'..','01_paper_implementation','data')
    try:
        x_all,y_all=load_test_data(data_dir)
        weights,bn_p=load_weights_and_bn(models_dir)
    except Exception as e:
        print(f"  ERROR: {e}\n  Run: cd 01_paper_implementation && python train_bnn.py"); sys.exit(1)
    base=accuracy(numpy_bnn_forward(x_all,weights,bn_p),y_all)
    print(f"  Baseline: {base:.2f}%")
    kl_ri={l:kl('row_inversion',l) for l in LAYER_NAMES}
    st=storage_bits(kl_ri)
    print(f"\n  2D Storage (row inversion): {st['total']:,} bits ({st['total']/1000:.2f} Kbits)")
    print("  (Most compact method — but limited to ~1% BER correction)")
    run_standalone_test()
    puf=NoisyPUFKeyManager(seed=999)
    print("\n  Attacker evaluation:")
    for method in SECURITY_METHODS:
        keys={l:puf.enroll(f'att_{method}_{l}',kl(method,l)) for l in LAYER_NAMES}
        att=evaluate_security_method(x_all,y_all,weights,bn_p,method,keys)
        print(f"    {method:<22}  attacker acc = {att:.2f}%")
    print(f"\nRunning BER sweep ({NUM_TRIALS} trials per point, low BER range) ...")
    t0=time.time()
    all_results={}
    for method in SECURITY_METHODS:
        all_results[method]=run_ber_sweep(weights,bn_p,x_all,y_all,method)
    print(f"\n  Completed in {time.time()-t0:.1f}s")
    os.makedirs('results',exist_ok=True)
    plot_results(all_results,base,'results')
    print("\n  Done!")

if __name__=='__main__':
    main()
