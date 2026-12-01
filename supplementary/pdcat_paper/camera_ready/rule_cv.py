"""Task-grouped offline rule-selection CV; no replay deployment bounds."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parent
POC=ROOT.parent.parent/'pdcat_poc'
sys.path.insert(0,str(POC))
from _e2r_router import Router,folds,label_table,obj_table,load_table,matrix,task_features,PRIMARY_ARMS,FEAT_TASK,SEEDS_ALL

def main():
    features=task_features(POC/'results_e2c/e2c_tasks.json')
    reports=[]
    for load in ['low','high']:
        table=load_table(ROOT/'inputs/primary'/f'{load}_tasks.json'); tasks=sorted({t for t,s in table})
        for kind in ['logreg','gbdt','cost_ridge','cost_gbdt']:
            predictions=[]
            for repeat in range(5):
                for fold,test in enumerate(folds(tasks,5,np.random.default_rng(repeat))):
                    train=[t for t in tasks if t not in set(test)]
                    router=Router(kind,PRIMARY_ARMS,FEAT_TASK)
                    router.fit(matrix(features,train,FEAT_TASK),label_table(table,train,SEEDS_ALL,PRIMARY_ARMS),obj_table(table,train,SEEDS_ALL,PRIMARY_ARMS))
                    picks=router.predict(matrix(features,test,FEAT_TASK))
                    for task,arm in zip(test,picks):
                        for seed in SEEDS_ALL:
                            predictions.append(dict(task_id=task,seed=seed,repeat=repeat,fold=fold,arm=arm,
                                objective=table[task,seed][arm],single_objective=table[task,seed]['singleE']))
            mean=float(np.mean([r['objective'] for r in predictions])); delta=float(np.mean([r['objective']-r['single_objective'] for r in predictions]))
            reports.append(dict(load=load,model=kind,mean=mean,delta_vs_single=delta,
                scope='5x5 task-grouped CV over nine rule outcomes; offline replay only',predictions=predictions))
    (ROOT/'analysis/rule_cv.json').write_text(json.dumps(reports,indent=2),encoding='utf8')
    print([{k:v for k,v in r.items() if k!='predictions'} for r in reports])
if __name__=='__main__':main()
