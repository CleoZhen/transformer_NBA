"""Compute repeat-test metrics, paired comparisons and error groups for Exp18."""
from exp18 import *
from final_eval import all_data
from review import metrics
import torch,hashlib
import numpy as np
import pandas as pd

@torch.no_grad()
def main():
    dev=s.samples()
    data,other=all_data(dev)
    ext=season_data(data)
    n=s.N+s.V
    old=pd.read_csv(RESULTS/'final/test_predictions.csv',dtype={'game_id':str})
    assert old.game_id.tolist()==data[0].game_id.iloc[n:].tolist()
    np.testing.assert_array_equal(old.win,data[0].win.iloc[n:])
    d=old.iloc[:,:10].copy()
    val=[]
    for k,name in [('01','Elo'),('02','XGBoost'),('03','LSTM'),('04','original')]:
        for i in ([0] if k in other else SEEDS):
            d[f'{name}_{i}']=old[f'{k}_{i}']
            if k in other:np.testing.assert_allclose(other[k][n:],d[f'{name}_{i}'],atol=1e-6)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    for name in names:
        ds=ext if name in ('season','full') else data
        args=[a[s.N:].to(device) for a in ds[2][:-1]]
        for seed in SEEDS:
            path=OUT/name/str(seed)
            record=load_run(path)
            ck=torch.load(path/'best.pt',weights_only=True,map_location=device)
            assert hashlib.sha256((path/'best.pt').read_bytes()).hexdigest()==record['hashes']['best.pt']
            assert record['best_epoch']==ck['epoch'] and ck['settings']['seed']==seed
            net=build(name).to(device).eval()
            net.load_state_dict(ck['state'])
            p=net(*(a[:s.V] for a in args)).sigmoid().cpu().numpy()
            ref=pd.read_csv(path/'predictions.csv',dtype={'game_id':str})
            assert ref.game_id.tolist()==dev[0].game_id.iloc[s.N:].tolist()
            np.testing.assert_allclose(p,ref.p_home,atol=1e-6)
            val.append(dict(model=name,seed=seed,epoch=ck['epoch'],parameters=sum(v.numel() for v in net.parameters()),**metrics(ref.actual,p.astype(float))))
            d[f'{name}_{seed}']=net(*(a[s.V:] for a in args)).sigmoid().cpu().numpy().astype(float)
    pd.DataFrame(val).to_csv(OUT/'validation.csv',index=False)
    d.to_csv(OUT/'repeat_predictions.csv',index=False)
    rows=[]
    for year in ['all',*sorted(d.season.unique())]:
        t=d if year=='all' else d[d.season==year]
        for col in d.columns[10:]:
            name,i=col.split('_')
            rows.append(dict(model=name,season=year,n=len(t),seed=int(i),**metrics(t.win,t[col].to_numpy())))
    r=pd.DataFrame(rows)
    r.to_csv(OUT/'runs.csv',index=False)
    means=r.groupby(['season','model'])[['accuracy','f1','auc','log_loss']].agg(['mean','std'])
    means.columns=['_'.join(pair) for pair in means.columns]
    means.to_csv(OUT/'summary.csv')
    print(means.loc['all'].iloc[:,::2].round(6))
    print(r[r.season!='all'].groupby(['model','season']).accuracy.mean().unstack())
    rows=[]
    for left,right in [('small','original'),('small','LSTM'),('time','small'),('season','small'),('full','small'),('full','LSTM'),('full','original')]:
        for i in SEEDS:
            a=d[f'{left}_{i}'].to_numpy()
            b=d[f'{right}_{i}'].to_numpy()
            ac=(a>=.5)==d.win.to_numpy()
            bc=(b>=.5)==d.win.to_numpy()
            ma,mb=metrics(d.win,a),metrics(d.win,b)
            rows.append(dict(model=left,reference=right,seed=i,fixed=(ac&~bc).sum(),broken=(bc&~ac).sum(),**{k:ma[k]-mb[k] for k in ma}))
    pd.DataFrame(rows).to_csv(OUT/'paired.csv',index=False)
    groups={'history':pd.cut(d.prior,[-1,4,19,39,82]),'b2b':2*d.b2b+d.opp_b2b,
            'elo':pd.cut(d.elo_diff.abs(),[-1,50,100,200,np.inf]),'winner':d.win,
            'form':pd.cut(d['shift'],[-1,.1,.25,1]),
            'rest':pd.cut(d[['rest_days','opp_rest_days']].min(axis=1,skipna=False),[-1,0,1,2,np.inf])}
    rows=[]
    for group,series in groups.items():
        for key,t in d.groupby(series.astype('string').fillna('NA')):
            for name in ['LSTM','original',*names]:
                p=t[[f'{name}_{i}' for i in SEEDS]].values
                y=t.win.values[:,None]
                rows.append(dict(group=group,category=key,n=len(t),model=name,accuracy=((p>=.5)==y).mean(),
                                 log_loss=-np.log(np.where(y,p,1-p)).mean()))
    pd.DataFrame(rows).to_csv(OUT/'slices.csv',index=False)

if __name__=='__main__':
    main()
