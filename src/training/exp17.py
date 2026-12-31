"""Exp17. Confirm the locked choice on later training seasons only."""
from exp16 import *
from exp08 import Recency

def season_inputs(data,year,w):
    g,a,b,batch=data
    d=pd.read_csv(ROOT/'data/processed/team_features.csv',nrows=2*len(g),dtype={'game_id':str})
    assert set(d.game_id)==set(g.game_id) and d.split.eq('train').all()
    d=d.sort_values(['season','team_id','game_date'])
    group=d.groupby(['team_id','season'])
    assert (group.game_date.shift().fillna('')<d.game_date).all()
    n=group.cumcount()
    f=group[['win','off_rating','def_rating']].transform(lambda z:z.shift().fillna(0).cumsum())
    f=(f+np.array([5.,1100.,1100.])).div(n+10,axis=0)
    f['net']=f.off_rating-f.def_rating
    f['count']=n
    assert (f.loc[n==0,'win']==.5).all()
    ref=f[d.season<year-1]
    assert len(ref)==2*a
    z=(f-ref.mean())/ref.std(ddof=0)
    z.index=pd.MultiIndex.from_frame(d[['game_id','team_id']])
    sides=[z.loc[pd.MultiIndex.from_arrays([g.game_id,g[k]])].to_numpy('float32') for k in ('team_id','opponent_id')]
    out=torch.cat([batch(w)[3],torch.as_tensor(np.concatenate(sides,axis=1),device=device)],1)
    assert torch.isfinite(out).all()
    return out


def checks(data):
    x,m,age,c,_=data[3](20)
    args=[v[:64] for v in (x,m,age,c)]
    for cls in [BaseTransformer,Recency]:
        torch.manual_seed(42)
        a=cls(16,5).to(device).eval()
        torch.manual_seed(42)
        b=Variant(choices['base'],cls==Recency).to(device).eval()
        torch.testing.assert_close(a(*args),b(*args))
    print('Baseline and recency parity passed',flush=True)


if __name__=='__main__':
    selection=(OUT/'choice.txt').read_text().strip()
    cfg=choices[selection]
    rows=[]
    for year in [2022,2023]:
        data=fold(year)
        checks(data)
        extra=season_inputs(data,year,cfg[0])
        for seed in (42,43,44):
            for name in ['base','lstm','selected','time','season','full']:
                if selection=='base' and name=='selected':
                    continue
                rows.append(run(data,'confirm',year,seed,name,choices['base'] if name in ['base','lstm'] else cfg,
                                extra if name in ['season','full'] else None))
                pd.DataFrame(rows).to_csv(OUT/'confirm.csv',index=False)
    t=pd.DataFrame(rows)
    cols=['accuracy','auc','log_loss','f1']
    avg=t.groupby('model')[cols].mean()
    avg.to_csv(OUT/'mean.csv')
    print(avg.round(6))
    t.groupby(['year','model'])[cols].mean().to_csv(OUT/'by_year.csv')
