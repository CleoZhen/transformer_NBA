"""Validation-only seed ensembles and error slices. Run from the repository root."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
R = ROOT/'results'
OUT = R/'exp11_review'
N,V = 15428,1230


def data():
    def read(name,n=N+V):
        return pd.read_csv(ROOT/f'data/processed/{name}.csv',dtype={'game_id':str},nrows=n)
    g=read('pregame').merge(read('labels'),on='game_id',validate='1:1')
    d=read('team_features',2*(N+V)).sort_values(['team_id','season','game_date'])
    assert g.split.tolist()==['train']*N+['validation']*V
    assert set(d.game_id)==set(g.game_id) and set(d.split)=={'train','validation'}
    by=d.groupby(['team_id','season'])
    assert (by.game_date.shift().fillna('')<d.game_date).all()
    d['prior']=by.cumcount()
    d['last5']=by.win.transform(lambda s:s.shift().rolling(5).mean())
    return g,d


def attach(g,d,cols):
    for key,prefix in [('team_id','h_'),('opponent_id','a_')]:
        t=d.set_index(['game_id','team_id'])[cols].add_prefix(prefix)
        g=g.join(t,on=['game_id',key],validate='1:1')
    return g


def metrics(y,p):
    return dict(correct=int(((p>=.5)==y).sum()),accuracy=((p>=.5)==y).mean(),
                f1=f1_score(y,p>=.5),auc=roc_auc_score(y,p),log_loss=log_loss(y,p))


def review(g,d):
    v=attach(g,d,['prior','last5']).iloc[N:].reset_index(drop=True)
    y=v.win.to_numpy()
    scores=[]
    for name in ['exp04_transformer','exp08_recency','exp10_combined']:
        cols=[]
        for seed in range(42,47):
            folder = (R/name if seed==42 else R/'multiseed'/str(seed)/name) if name.startswith('exp04') else R/'v2'/name/str(seed)
            saved=pd.read_csv(folder/'predictions.csv',dtype={'game_id':str})
            assert saved.game_id.equals(v.game_id) and saved.actual.equals(v.win)
            cols.append(saved.p_home.to_numpy())
        p=np.mean(cols,axis=0)
        v[name]=p
        scores.append(dict(model=name,**metrics(y,p)))
    v['shared_error']=((v[[r['model'] for r in scores]].to_numpy()>=.5)!=y[:,None]).all(1)
    v['wrong']=(v.exp08_recency>=.5)!=y
    v['confidence']=.5+(v.exp08_recency-.5).abs()
    v['elo_gap']=pd.cut(v.elo_diff.abs(),[-1,50,100,200,np.inf])
    v['history']=pd.cut(v[['h_prior','a_prior']].min(axis=1),[-1,4,19,39,81])
    v['schedule']=np.select([v.b2b>v.opp_b2b,v.b2b<v.opp_b2b,v.b2b.eq(1)],['home','away','both'],default='neither')
    v['form']=pd.cut((v.h_last5-v.a_last5).abs().round(3),[-1,.2,.4,1]).astype('string').fillna('missing')
    v['confidence_bin']=pd.cut(v.confidence,[.5,.6,.7,.8,1],include_lowest=True)
    rows=[]
    for col in ['elo_gap','history','schedule','form','confidence_bin']:
        for k,t in v.groupby(col,observed=True):
            rows.append(dict(feature=col,group=str(k),n=len(t),errors=t.wrong.sum(),
                             shared=t.shared_error.sum(),acc=1-t.wrong.mean(),confidence=t.confidence.mean()))
    OUT.mkdir(exist_ok=True)
    v.to_csv(OUT/'games.csv',index=False)
    for name,records in [('slices',rows),('ensemble',scores)]:
        t=pd.DataFrame(records)
        t.to_csv(OUT/f'{name}.csv',index=False)
        print(t.round(5).to_string(index=False))


if __name__=='__main__':
    review(*data())
