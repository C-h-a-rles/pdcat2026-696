"""Re-evaluate saved routers and ablations without training or LLM calls.

Calibration is descriptive on the checkpoint-selection validation split.
Regret uses untouched myopic costs, including for the cost-feature ablation.
"""
from __future__ import annotations
import csv
import hashlib
import json
import sys
import zlib
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
POC=ROOT.parent.parent/'pdcat_poc'
sys.path.insert(0,str(POC))
# Reuse the existing offline import shim where parquet loading is unavailable.
import _e2c3_feature_ablation as original
from pdcat.e2a.allocators import build_model,forward_scores,load_samples,_to_tensors
torch.set_num_threads(4)
OUT=ROOT/'analysis'

def evaluate(path,kind,data,blocks,output_prefix):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    model=build_model(kind,hgnn_width=int(payload.get('width',1)),readout=payload.get('readout','mean'))
    model.load_state_dict(payload['state_dict']); model.eval()
    changed=original.zero_blocks(data,blocks)
    with torch.no_grad(): scores=forward_scores(model,kind,_to_tensors(changed,'cpu')).numpy()
    legal=np.arange(scores.shape[1])[None,:]<data['n_cand'][:,None]
    masked=np.where(legal,scores,np.inf); picks=masked.argmin(1); index=np.arange(len(picks))
    pred=scores[index,data['chosen']]*50; target=data['cost']
    original_cost=data['cand'][:,:,14]*100
    regret=original_cost[index,picks]-np.where(legal,original_cost,np.inf).min(1)
    result={'checkpoint':str(path.relative_to(POC)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'kind':kind,'width_multiplier':payload.get('width',1),'n':len(picks),
            'mse_scaled':float(np.mean(((pred-target)/50)**2)),
            'mae_objective':float(np.mean(np.abs(pred-target))),
            'bias_objective':float(np.mean(pred-target)),
            'logged_action_agreement':float(np.mean(picks==data['chosen'])),
            'myopic_regret':float(regret.mean()),'stored_report':payload.get('report',{})}
    rows=[]
    for i in index:
        rows.append({'task_id':str(data['task_id'][i]),'chosen':int(data['chosen'][i]),
            'candidate_count':int(data['n_cand'][i]),'picked':int(picks[i]),
            'predicted_objective':float(pred[i]),'observed_objective':float(target[i]),
            'candidate_predictions':[float(x*50) for x in scores[i,:data['n_cand'][i]]]})
    (OUT/(output_prefix+'_predictions.json')).write_text(json.dumps(rows,indent=2),encoding='utf-8')
    bins=[]
    for indices in np.array_split(np.argsort(pred,kind='stable'),5):
        bins.append({'n':len(indices),'predicted_mean':float(pred[indices].mean()),
                     'observed_mean':float(target[indices].mean())})
    result['calibration_bins']=bins
    return result

def main():
    OUT.mkdir(exist_ok=True)
    data=load_samples(POC/'results_e2c3/decisions.npz')
    is_val=np.array([zlib.crc32(str(t).encode())%100<20 for t in data['task_id']])
    assert is_val.sum()==224 and len(is_val)==832
    val={k:v[is_val] for k,v in data.items() if v.shape[:1]==is_val.shape}
    assert set(data['task_id'][~is_val]).isdisjoint(set(val['task_id']))
    deployed=[]; ablations=[]
    for kind in ['mlp','cgat','hgnn']:
        deployed.append(evaluate(POC/f'results_e2c3/allocator_{kind}.pt',kind,val,[],kind))
    for kind,name,blocks in original.VARIANTS:
        row=evaluate(POC/f'results_e2c3/ablation/{kind}_{name}.pt',kind,val,blocks,kind+'_'+name)
        row['variant']=name; ablations.append(row)
    # Diagnostic feature permutations: score changed inputs, measure untouched costs.
    importance=[]
    for kind in ['cgat','hgnn']:
        path=POC/f'results_e2c3/allocator_{kind}.pt'
        payload=torch.load(path,map_location='cpu',weights_only=True)
        model=build_model(kind,hgnn_width=int(payload.get('width',1)))
        model.load_state_dict(payload['state_dict']); model.eval()
        with torch.no_grad(): base=forward_scores(model,kind,_to_tensors(val,'cpu')).numpy()
        legal=np.arange(base.shape[1])[None,:]<val['n_cand'][:,None]
        before=np.where(legal,base,np.inf).argmin(1)
        for name,key,cols in [('partition','node',[10]),('pressure','node',[15,16,17]),
                               ('candidate_prior','cand',[11,12,13]),('candidate_composition','cand',list(range(7)))]:
            changed={k:v.copy() for k,v in val.items()}; rng=np.random.default_rng(20261103)
            perm=rng.permutation(len(before))
            if key=='node':
                for col in cols: changed[key][:,0,col]=val[key][perm,0,col]
                if name=='pressure':
                    for col in cols: changed['node'][:,:,col]=val['node'][perm,:,col]; changed['cand'][:,:,col]=val['cand'][perm,:,col]
            else:
                for col in cols: changed[key][:,:,col]=val[key][perm,:,col]
            with torch.no_grad(): scores=forward_scores(model,kind,_to_tensors(changed,'cpu')).numpy()
            picks=np.where(legal,scores,np.inf).argmin(1)
            importance.append({'kind':kind,'block':name,'pick_flip':float(np.mean(before!=picks)),
                               'scope':'single fixed permutation; validation-state perturbation, not causal importance'})
    result={'n_train':608,'n_val':224,'n_train_tasks':len(set(data['task_id'][~is_val])),
        'n_val_tasks':len(set(val['task_id'])),'deployed':deployed,'ablations':ablations,
        'feature_permutations':importance,'calibration_scope':'checkpoint-selection validation, not independent calibration',
        'ablation_scope':'saved 600-epoch seed-7 models; not re-executed policies or matched 1200-epoch deployment HGNN'}
    (OUT/'router_diagnostics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    tex=[r'\begin{table}[t]',r'\caption{Validation diagnostics (224 decisions, 14 tasks). MSE uses $J/50$; agreement means logged exploration, not optimal labels. Panels have different training budgets; compare ablations only within B.}',r'\label{tab:router-diagnostics}',r'\centering\small',r'\begin{tabular}{lrrr}',r'\hline',r'Model / ablation & MSE & Agreement (\%) & Myopic regret \\',r'\hline',r'\multicolumn{4}{l}{A: Deployed checkpoints (MLP/CGAT 300, HGNN 1,200 epochs)} \\']
    for r in deployed: tex.append(f"Deployed {r['kind'].upper()} & {r['mse_scaled']:.4f} & {100*r['logged_action_agreement']:.1f} & {r['myopic_regret']:.2f} "+r'\\')
    tex.extend([r'\hline',r'\multicolumn{4}{l}{B: Matched HGNN ablations (600 epochs, seed 7)} \\'])
    names={'baseline':'Full-feature baseline','no_partitioned_flag':'Without partition flag','no_pressure':'Without pressure','no_cand_prior':'Without candidate prior','no_cand_composition':'Without composition','no_myopic_cost':'Without myopic cost'}
    for r in ablations:
        if r['kind']!='hgnn':continue
        tex.append(f"{names[r['variant']]} & {r['mse_scaled']:.4f} & {100*r['logged_action_agreement']:.1f} & {r['myopic_regret']:.2f} "+r'\\')
    tex += [r'\hline',r'\end{tabular}',r'\end{table}']
    (OUT/'router_diagnostics.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(5,3.4))
    for r in deployed:
        ax.plot([b['predicted_mean'] for b in r['calibration_bins']],
                [b['observed_mean'] for b in r['calibration_bins']],marker='o',label=r['kind'].upper())
    ax.plot([0,90],[0,90],'k--',linewidth=.8); ax.set(xlabel='Mean predicted objective',ylabel='Mean observed objective',title='Validation calibration (five equal-count bins)'); ax.legend(); fig.tight_layout()
    fig.savefig(OUT/'calibration.png',dpi=180); fig.savefig(OUT/'calibration.pdf'); plt.close(fig)
    print(json.dumps({k:result[k] for k in ['n_train','n_val','feature_permutations']},indent=2))
    print([(r['kind'],r['mse_scaled'],r['bias_objective']) for r in deployed])

if __name__=='__main__':main()
