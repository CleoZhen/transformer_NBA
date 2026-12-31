"""Fixed evaluation. Rebuild pregame inputs independently, verify development parity before testing."""
import hashlib,sys,json
from exp14_15 import *
from exp13 import Content,Decay
from repeat import location
from review import metrics
from sklearn.metrics import log_loss

OUT=RESULTS/'final'
models={'03':LSTM,'04':BaseTransformer,'08':Recency,'13A':Content,'13B':Decay,
        '14A':Concat,'14B':Season,'15':Full}
def folder(k,i):
    if k=='03' and i==42: return 'exp03_lstm'
    if k=='04': return location('exp04_transformer',i)
    if k in ('08','13A','13B'):
        return 'v2/'+{'08':'exp08_recency','13A':'exp13a_content','13B':'exp13b_decay'}[k]+f'/{i}'
    return f'planned/exp{k.lower()}/{i}'


def all_data(base):
    def read(f):return pd.read_csv(s.ROOT/f'data/processed/{f}.csv',dtype={'game_id':str})
    g=read('pregame').merge(read('labels'),on='game_id',validate='1:1')
    n=s.N+s.V
    assert g.game_id.iloc[:n].tolist()==base[0].game_id.tolist()
    assert g.split.iloc[n:].eq('test').all() and g.game_date.iloc[n:].min()>g.game_date.iloc[:n].max()
    d=read('team_features').sort_values(['season','team_id','game_date']).reset_index(drop=True)
    assert d.groupby('game_id').size().eq(2).all() and set(d.loc[d.target_ok,'game_id'])==set(g.game_id)
    def transform(frame,key):
        st=base[1][key]
        return np.nan_to_num((frame[st['columns']].to_numpy(float)-st['mean'])/st['std']).astype('float32')
    idx=pd.Series(d.index,index=pd.MultiIndex.from_frame(d[['game_id','team_id']]))
    pos=np.stack([idx.loc[pd.MultiIndex.from_arrays([g.game_id,g[k]])].to_numpy() for k in ['team_id','opponent_id']],1)
    by=d.groupby(['season','team_id'])
    count=by.cumcount().to_numpy()[pos]
    g['prior']=count.min(1)
    form=by.win.transform(lambda x:x.shift().rolling(5).mean()).to_numpy()[pos]
    long=by.win.transform(lambda x:x.shift().expanding().mean()).to_numpy()[pos]
    g['shift']=np.max(abs(form-long),axis=1)
    length=count.clip(max=20)
    mask=np.arange(20)<length[...,None]
    ix=np.where(mask,(pos-length)[...,None]+np.arange(20),0)
    dates=pd.to_datetime(d.game_date).to_numpy().astype('datetime64[D]').astype(int)
    age=np.where(mask,dates[pos][...,None]-dates[ix],0)
    assert (age[mask]>0).all()
    ts=[torch.from_numpy(a) for a in (transform(d,'history')[ix]*mask[...,None],mask,age,transform(g,'current'),g.win.to_numpy('float32'))]
    for a,b in zip(ts,base[2]): torch.testing.assert_close(a[:n],b)
    import xgboost as xgb
    hist=s.CFG['selected_history']
    means=by[hist].transform(lambda x:x.shift().rolling(20,min_periods=1).mean())
    frame=pd.concat([means.iloc[pos[:,i]].reset_index(drop=True).add_prefix(p) for i,p in enumerate(['home_','away_'])]+[g[s.CFG['selected_current']]],axis=1)
    model=xgb.XGBClassifier()
    model.load_model(RESULTS/'exp02_xgboost/model.ubj')
    preds={'01':1/(1+10**(-g.elo_diff.to_numpy()/400)),'02':model.predict_proba(frame)[:,1]}
    for k,name in [('01','exp01_elo'),('02','exp02_xgboost')]:
        np.testing.assert_allclose(preds[k][s.N:n],pd.read_csv(RESULTS/name/'predictions.csv').p_home,atol=1e-6)
    return (g,base[1],ts),preds


@torch.no_grad()
def evaluate(test=False):
    OUT.mkdir(exist_ok=True)
    dev=s.samples()
    data,other=all_data(dev) if test else (dev,{})
    ext=season_data(data)
    g=data[0]
    start=s.N+s.V if test else s.N
    out=g.iloc[start:][['game_id','season','win','b2b','opp_b2b','rest_days','opp_rest_days','elo_diff']].copy()
    if test:out[['prior','shift']]=g.iloc[start:][['prior','shift']]
    rows=[]
    gate_rows=[]
    device='cuda' if torch.cuda.is_available() else 'cpu'
    def add(k,seed,p):
        out[k+'_'+str(seed)]=p
        for year in ['all']+(sorted(out.season.unique()) if test else []):
            keep=np.ones(len(out),bool) if year=='all' else out.season.eq(year).to_numpy()
            rows.append(dict(model='Exp'+k,seed=seed,season=year,n=int(keep.sum()),**metrics(out.win.to_numpy()[keep],p[keep])))
    for k,p in other.items():add(k,0,p[start:])
    for k,cls in models.items():
        ds=ext if k in ['14A','14B','15'] else data
        args=[v[s.N:].to(device) for v in ds[2][:-1]]
        for seed in SEEDS:
            path=RESULTS/folder(k,seed)
            rec=load_run(path)
            assert rec['settings']['seed']==seed
            assert hashlib.sha256((path/'best.pt').read_bytes()).hexdigest()==rec['hashes']['best.pt']
            ck=torch.load(path/'best.pt',map_location=device,weights_only=True)
            assert ck['epoch']==rec['best_epoch']
            net=cls(16,args[-1].shape[-1]).to(device).eval()
            net.load_state_dict(ck['state'])
            gates=[]
            if hasattr(net,'gate'):
                net.gate.register_forward_hook(lambda m,i,o:gates.append(o.sigmoid().reshape(-1,2).cpu().numpy()))
            p=net(*(v[:s.V] for v in args)).sigmoid().cpu().numpy().astype(float)
            saved=pd.read_csv(path/'predictions.csv',dtype={'game_id':str})
            assert saved.game_id.tolist()==g.game_id.iloc[s.N:s.N+s.V].tolist()
            np.testing.assert_allclose(p,saved.p_home,atol=1e-6)
            if test:
                p=net(*(v[s.V:] for v in args)).sigmoid().cpu().numpy().astype(float)
            add(k,seed,p)
            if gates:
                valid=args[1][start-s.N:].any(-1).cpu().numpy()
                gate_rows.append(dict(model=k,seed=seed,season_weight=gates[-1][valid].mean()))
            if isinstance(net,Recency):
                gate_rows.append(dict(model=k,seed=seed,rate=torch.nn.functional.softplus(net.raw_rate).item()))
    tag='test' if test else 'validation'
    df=pd.DataFrame(rows)
    df.to_csv(OUT/f'{tag}_runs.csv',index=False)
    out.to_csv(OUT/f'{tag}_predictions.csv',index=False)
    pd.DataFrame(gate_rows).to_csv(OUT/f'{tag}_parameters.csv',index=False)
    summary=df.groupby(['season','model'])[['accuracy','f1','auc','log_loss']].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary.to_csv(OUT/f'{tag}_summary.csv')
    print(summary.loc['all'].iloc[:,::2].round(5))
    if test:print(out.groupby('season').size())

if __name__=='__main__':
    evaluate('--test' in sys.argv)

