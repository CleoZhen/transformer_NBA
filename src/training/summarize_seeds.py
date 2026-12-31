"""Audit the predictions and calculate paired differences by training seed."""
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, log_loss
from repeat import MODELS, SEEDS, RESULTS, load_run, location

METRICS = ['accuracy', 'f1', 'auc', 'log_loss']
OUT = RESULTS/'multiseed'


def audit():
    rows = []
    reference = None
    digest = load_run('exp04_transformer')['tensor_sha256']
    for seed in SEEDS:
        for name in MODELS:
            folder = location(name,seed)
            run = load_run(folder)
            assert run['settings'] == dict(load_run(name)['settings'], seed=seed)
            assert run['tensor_sha256'] == digest and run['test'] == 0
            assert run['train'] == 15428 and run['threshold'] == .5
            path = RESULTS/folder
            for f in ['predictions.csv','best.pt']:
                assert hashlib.sha256((path/f).read_bytes()).hexdigest() == run['hashes'][f]
            p = pd.read_csv(path/'predictions.csv',dtype={'game_id':str})
            keys = p[['game_id','date','home_id','away_id','actual']]
            if reference is None:
                reference = keys
            assert keys.equals(reference) and len(p)==1230 and p.game_id.is_unique
            y, prob = p.actual, p.p_home
            pred = (prob >= .5).astype(int)
            assert (pred == p.prediction).all()
            scores = dict(accuracy=accuracy_score(y,pred), f1=f1_score(y,pred),
                          auc=roc_auc_score(y,prob), log_loss=log_loss(y,prob))
            for k,v in scores.items():
                np.testing.assert_allclose(v, run['metrics'][k], atol=1e-7)
            logs = pd.read_csv(path/'epochs.csv')
            assert logs.loc[logs.val_loss.idxmin(),'epoch'] == run['best_epoch']
            rows.append(dict(model=name,seed=seed,**scores,correct=int((y==pred).sum()),
                             best_epoch=run['best_epoch'],epochs=len(logs)))
    return pd.DataFrame(rows)


def summarize():
    data = audit()
    data.to_csv(OUT/'runs.csv',index=False)
    summary = data.groupby('model')[METRICS].agg(['mean','std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary.to_csv(OUT/'summary.csv')
    print(summary.round(6).to_string())
    rows = []
    names = list(MODELS)
    for a,b in [(1,0),(2,0),(3,0),(3,1),(3,2)]:
        def subset(i):
            return data[data.model==names[i]].set_index('seed')[METRICS]
        diff = subset(a)-subset(b)
        for metric,d in diff.items():
            wins = (d<0) if metric=='log_loss' else (d>0)
            rows.append(dict(model=names[a],reference=names[b],metric=metric,
                             mean_delta=d.mean(),std_delta=d.std(),wins=int(wins.sum()),
                             ties=int((d==0).sum()),**{f'seed_{s}':v for s,v in d.items()}))
    paired = pd.DataFrame(rows)
    paired.to_csv(OUT/'paired.csv',index=False)
    print(paired.pivot(index=['model','reference'],columns='metric',values='wins'))


if __name__ == '__main__':
    summarize()
