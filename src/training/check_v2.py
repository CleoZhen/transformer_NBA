"""Replay V2 checkpoints and compare against the original seed-matched models."""
import sys
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, log_loss
from exp09_10 import Recency, Trend, CombinedV2
from repeat import SEEDS, RESULTS, load_run
from sequence import samples, N

OUT = RESULTS/'v2'
MODELS = {'exp08_recency':Recency,'exp09_trend':Trend,'exp10_combined':CombinedV2}
METRICS = ['accuracy','f1','auc','log_loss']


@torch.no_grad()
def main(time_only=False):
    games,_,data = samples()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x,mask,age,c,y = [t[N:].to(device) for t in data]
    y = y.cpu().numpy()
    old = pd.read_csv(RESULTS/'multiseed/runs.csv')
    rows, checks = [], []
    for name,cls in MODELS.items():
        if time_only and cls != Recency:
            continue
        for seed in SEEDS:
            path = OUT/name/str(seed)
            rec = load_run(path)
            assert rec['settings']['seed']==seed and rec['test']==0
            assert rec['tensor_sha256']==load_run('exp04_transformer')['tensor_sha256']
            net = cls(16,5).to(device).eval()
            ckpt = torch.load(path/'best.pt',map_location=device,weights_only=True)
            assert ckpt['epoch']==rec['best_epoch']
            net.load_state_dict(ckpt['state'])
            def predict(days=age):
                return net(x,mask,days,c).sigmoid().cpu().numpy().astype(float)
            p = predict()
            saved = pd.read_csv(path/'predictions.csv',dtype={'game_id':str})
            assert saved.game_id.tolist()==games.game_id.iloc[N:].tolist()
            np.testing.assert_array_equal(saved.actual,y)
            np.testing.assert_allclose(p,saved.p_home,atol=1e-6)
            scores = dict(accuracy=accuracy_score(y,p>=.5),f1=f1_score(y,p>=.5),
                          auc=roc_auc_score(y,p),log_loss=log_loss(y,p))
            for k,v in scores.items():
                np.testing.assert_allclose(v,rec['metrics'][k],atol=1e-6)
            key = dict(model=name,seed=seed)
            rows.append(dict(**key,**scores,correct=int(((p>=.5)==y).sum()),
                             best_epoch=rec['best_epoch'],epochs=rec['epochs']))
            def effect(mode,q,value):
                checks.append(dict(**key,mode=mode,parameter=value,
                    mean_abs_pp=np.abs(q-p).mean()*100,loss_delta=log_loss(y,q)-scores['log_loss']))
            if isinstance(net,Recency):
                rate = torch.nn.functional.softplus(net.raw_rate).item()
                q = predict(age+7*mask.long())
                assert np.abs(q-p).mean()>0
                effect('plus7',q,rate)
                raw = net.raw_rate.clone()
                net.raw_rate.fill_(-100)
                effect('no_decay',predict(),rate)
                net.raw_rate.copy_(raw)
            if hasattr(net,'trend_gate'):
                g = []
                def off(m,i,o):
                    g.append(o.sigmoid()[mask.sum(-1).flatten()>5].mean().item())
                    return torch.full_like(o,-100)
                hook = net.trend_gate.register_forward_hook(off)
                q = predict()
                hook.remove()
                effect('no_trend',q,g[0])
    runs = pd.concat([old,pd.DataFrame(rows)],ignore_index=True)
    assert not runs.duplicated(['model','seed']).any()
    summary = runs.groupby('model')[METRICS].agg(['mean','std'])
    summary.columns = ['_'.join(pair) for pair in summary.columns]
    prefix = 'time_' if time_only else ''
    runs.to_csv(OUT/(prefix+'runs.csv'),index=False)
    summary.to_csv(OUT/(prefix+'summary.csv'))
    effects = pd.DataFrame(checks)
    effects.to_csv(OUT/(prefix+'effects.csv'),index=False)
    print(summary.round(6).to_string())
    print(effects.groupby(['model','mode']).mean().to_string())
    paired = []
    for a,b in [(8,4),(8,5),(9,4),(9,6),(10,4),(10,7),(10,8),(10,9)]:
        if time_only and a>8:
            continue
        def select(i):
            return runs[runs.model.str.startswith(f'exp{i:02d}_')].set_index('seed')[METRICS]
        delta = select(a)-select(b)
        assert len(delta)==5 and delta.notna().all().all()
        for k,d in delta.items():
            paired.append(dict(model=a,reference=b,metric=k,mean_delta=d.mean(),
                               wins=int(((d<0) if k=='log_loss' else (d>0)).sum()),
                               **{f'seed_{s}':v for s,v in d.items()}))
    pd.DataFrame(paired).to_csv(OUT/(prefix+'paired.csv'),index=False)


if __name__=='__main__':
    main('--time-only' in sys.argv)
