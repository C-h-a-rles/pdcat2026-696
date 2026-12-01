"""Camera-ready episode analysis. Stdlib only; never runs LLM inference.

Families are fixed for this revision, not claimed as preregistered:
each experiment group x metric includes all listed contrasts and load points.
All policy contrasts use Single from the same experiment/load/seed.
"""
from __future__ import annotations
import csv
import hashlib
import itertools
import json
import math
import statistics as st
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
OUT = ROOT / "analysis"
SEEDS = tuple(range(301, 306))
T = 2.7764451051977987

def signflip(d):
    observed = abs(st.mean(d))
    return sum(abs(st.mean(a*b for a,b in zip(signs,d))) >= observed-1e-12
               for signs in itertools.product((-1,1),repeat=len(d))) / 2**len(d)

def holm(p):
    order=sorted(range(len(p)),key=p.__getitem__); out=[0.0]*len(p); last=0.0
    for rank,i in enumerate(order):
        last=max(last,(len(p)-rank)*p[i]); out[i]=min(1.0,last)
    return out

def bh(p):
    order=sorted(range(len(p)),key=p.__getitem__); out=[0.0]*len(p); last=1.0
    for rank in reversed(range(len(p))):
        i=order[rank]; last=min(last,p[i]*len(p)/(rank+1)); out[i]=last
    return out

def stats(d):
    mean=st.mean(d); sd=st.stdev(d); half=T*sd/math.sqrt(len(d))
    return dict(mean_delta=mean,sd_delta=sd,d_z=mean/sd if sd else None,
                ci_low=mean-half,ci_high=mean+half,p_exact=signflip(d),
                **{f"delta_{s}":v for s,v in zip(SEEDS,d)})

def read(relative):
    return json.loads((INPUT/relative).read_text(encoding="utf-8"))

def main():
    OUT.mkdir(exist_ok=True)
    assert signflip([1,2,3,4,5])==.0625
    assert bh([.0625]*12)==[.0625]*12
    assert holm([.0625]*12)==[.75]*12
    metadata=read("experiment_sources.json"); result=[]; components={}; records=0
    for spec in metadata:
        taskrows=read(spec["tasks"])["rows"]; cells=read(spec["cells"])["rows"]
        base=spec["baseline"]; groups={}; ids=None
        for c in cells:
            arm,seed=c["allocator"],c["seed"]
            rows=[r for r in taskrows if r["allocator"]==arm and r["seed"]==seed]
            assert len(rows)==spec["n_tasks"] and len({r['task_id'] for r in rows})==len(rows)
            assert all(r['served'] and not r['error'] for r in rows)
            assert all(r['arrival']<=r['dispatch']<=r['completion'] for r in rows)
            current={r['task_id'] for r in rows}
            if ids is None: ids=current
            assert current==ids
            m={"success":st.mean(r['success'] for r in rows),
               "wait":st.mean(r['dispatch']-r['arrival'] for r in rows),
               "execution":st.mean(r['completion']-r['dispatch'] for r in rows),
               "tokens":st.mean(r['tokens'] for r in rows)}
            m['objective']=60*(1-m['success'])+m['wait']+m['execution']+m['tokens']/400
            assert abs(m['objective']-c['objective'])<1e-8
            assert abs(m['success']-c['success_rate'])<1e-8
            assert (arm,seed) not in groups
            groups[arm,seed]=(m,{r['task_id']:r['arrival'] for r in rows})
            records+=len(rows)
        arms=sorted({a for a,s in groups})
        assert set(groups)=={(a,s) for a in arms for s in SEEDS}
        for a,s in groups: assert groups[a,s][1]==groups[base,s][1]
        key=spec['group']+'/'+spec['load']
        components[key]={a:{k:st.mean(groups[a,s][0][k] for s in SEEDS)
                             for k in groups[a,SEEDS[0]][0]} for a in arms}
        for arm in arms:
            if arm==base: continue
            for metric in ['objective','success']:
                d=[groups[arm,s][0][metric]-groups[base,s][0][metric] for s in SEEDS]
                result.append(dict(group=spec['group'],load=spec['load'],arm=arm,
                    baseline=base,metric=metric,n=5,family=spec['group']+'/'+metric,**stats(d)))
    for family in sorted({r['family'] for r in result}):
        members=[r for r in result if r['family']==family]; ps=[r['p_exact'] for r in members]
        for r,h,q in zip(members,holm(ps),bh(ps)):
            r.update(family_size=len(ps),p_holm=h,q_bh=q)
    with (OUT/'paired_statistics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0])); w.writeheader(); w.writerows(result)
    replay={}
    for spec in metadata:
        if spec['group']!='primary': continue
        rows=read(spec['tasks'])['rows']; arms=['singleE','r6xinf','rinfxinf']
        table={(r['task_id'],r['seed'],r['allocator']):60*(1-r['success'])+r['completion']-r['arrival']+r['tokens']/400 for r in rows}
        tasks=sorted({r['task_id'] for r in rows}); best=min(arms,key=lambda a:st.mean(table[t,s,a] for t in tasks for s in SEEDS))
        loo=[]; hindsight=[]; agreement=[]
        for t in tasks:
            winners=[min(arms,key=lambda a:table[t,s,a]) for s in SEEDS]
            agreement.append(max(Counter(winners).values())/len(SEEDS))
            for s in SEEDS:
                chosen=min(arms,key=lambda a:st.mean(table[t,u,a] for u in SEEDS if u!=s))
                loo.append(table[t,s,best]-table[t,s,chosen])
                hindsight.append(table[t,s,best]-min(table[t,s,a] for a in arms))
        replay[spec['load']]={'catalogue':arms,'fixed_comparator':best,'loo_gain':st.mean(loo),
            'hindsight_gain':st.mean(hindsight),'mean_modal_winner_fraction':st.mean(agreement),
            'tasks_with_same_winner_all_seeds':sum(v==1 for v in agreement),'task_count':len(tasks)}
    hashes={p.relative_to(INPUT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(INPUT.rglob('*')) if p.is_file()}
    audit={'source_hashes':hashes,'records':records,'components':components,'replay':replay,
           'comparisons':result,'assumptions':'Episode pairing; sign symmetry/exchangeability under null; '
           't intervals approximate normality; fixed task sets; families fixed at revision, not preregistered'}
    (OUT/'statistical_audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    report=['# Frozen camera-ready statistical analysis','',
        'Unit: five paired episodes, not individual queued tasks. Positive objective differences mean higher cost.',
        'Primary correction: Holm. BH is supplied for transparency, not used to select conclusions.',
        'Families: primary 24, sweep 12, natural 2 comparisons per metric, spanning both/all loads.',
        'Two-sided sign-flip tests enumerate 32 signs (null sign symmetry required). Minimum attainable p = 0.0625.',
        'BH has no universal 0.75 lower bound: twelve p values of 0.0625 give twelve q values of 0.0625.',
        '95% t intervals are unadjusted estimation intervals, not multiplicity-adjusted decisions.','']
    for family in sorted({r['family'] for r in result}):
        rr=[r for r in result if r['family']==family]
        report.append(f"- {family}: m={len(rr)}, min p={min(r['p_exact'] for r in rr):.6f}, min Holm={min(r['p_holm'] for r in rr):.6f}, min BH={min(r['q_bh'] for r in rr):.6f}")
    report+=['','No exact test rejects at 0.05; this is not evidence of equivalence.',
             'Standardized d_z is descriptive and unstable with n=5. Success contrasts use episode proportions.',
             'Historical task-level McNemar/Wilcoxon inferential claims and 1.7-point noise-floor interpretations are superseded.']
    (OUT/'STATISTICAL_REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    labels={'r6xinf':'Bounded','rinfxinf':'Always','mlp':'MLP','cgat':'CGAT','hgnn':'HGNN','naturalTeam':'Natural-Team'}
    tex=[r'\begin{table}[t]',r'\caption{Principal teaming rules, all learned routers, and the natural contrast versus Single. Unadjusted 95\% $t$ intervals, exact sign-flip $p$, and Holm $p_H$. Full rule-control and success families are in the CSV.}',r'\label{tab:exact}',r'\centering\small',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{llrrrr}',r'\hline',r'Policy & Load & $\Delta J$ [95\% CI] & $d_z$ & $p$ & $p_H$ \\',r'\hline']
    for r in result:
        if r['metric']!='objective' or r['group']=='sweep' or r['arm'] not in labels: continue
        tex.append(f"{labels[r['arm']]} & {r['load']} & ${r['mean_delta']:+.2f}\\;[{r['ci_low']:+.2f},{r['ci_high']:+.2f}]$ & ${r['d_z']:.2f}$ & {r['p_exact']:.4f} & {r['p_holm']:.3f} "+r'\\')
    tex += [r'\hline',r'\end{tabular}',r'\end{table}']
    (OUT/'exact_statistics.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
    print('\n'.join(report)); print('Replay',replay)

if __name__=='__main__': main()
