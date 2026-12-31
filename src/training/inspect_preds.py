from pathlib import Path
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[2]/'results'
O=R/'final/analysis'
O.mkdir(exist_ok=True)
d=pd.read_csv(R/'final/test_predictions.csv')
seeds=range(42,47)
p={k:d[[f'{k}_{s}' for s in seeds]].values for k in ['03','04','08','14B','15','13A','13B']}
y=d.win.values[:,None]
ok={k:(v>=.5)==y for k,v in p.items()}
l={k:-np.log(np.where(y,v,1-v)) for k,v in p.items()}
a,b,c,e,f=[ok[k] for k in p][:5]
groups={'all':np.ones(len(d)),'year':d.season,'b2b':2*d.b2b+d.opp_b2b,'rest':pd.cut(d[['rest_days','opp_rest_days']].min(axis=1,skipna=False),[-1,0,1,2,100]),'history':pd.cut(d.prior,[-1,4,19,39,82]),'elo':pd.cut(d.elo_diff.abs(),[-1,50,100,200,999]),'form':pd.cut(d['shift'],[-1,.1,.25,1]),'winner':d.win}
rows=[]
for name,group in groups.items():
 for v,ix in d.groupby(pd.Series(group).astype("string").fillna("NA")).groups.items():
  r=dict(group=name,value=v,n=len(ix))
  for k in p:
   r[k]=100*ok[k][ix].mean()
   r['net'+k]=(ok[k][ix].sum()-b[ix].sum())/5
   r['dl'+k]=(l[k][ix]-l['04'][ix]).mean()
  rows.append(r)
t=pd.DataFrame(rows)
t.to_csv(O/'groups.csv',index=False)
print(t[['group','value','n','03','04','08','14B','15','net03','net08','net14B','net15']].round(2).to_string(index=False))
r=[]
for j,s in enumerate(seeds):
 row=dict(seed=s,both=((~b&c&e)[:,j]).sum(),only_time=(~b&c&~e)[:,j].sum(),only_season=(~b&~c&e)[:,j].sum(),unique=(~b&~c&~e&f)[:,j].sum(),lost=(b&c&e&~f)[:,j].sum())
 for k in p:
  row['fix'+k]=(~b&ok[k])[:,j].sum()
  row['break'+k]=(b&~ok[k])[:,j].sum()
 r.append(row)
t=pd.DataFrame(r)
print(t.mean().to_dict())
t.to_csv(O/'changes.csv',index=False)
r=[]
for j,s in enumerate(seeds):
 for k,path in [('03','exp03_lstm' if s==42 else f'planned/exp03/{s}'),('04','exp04_transformer' if s==42 else f'multiseed/{s}/exp04_transformer'),('08',f'v2/exp08_recency/{s}'),('15',f'planned/exp15/{s}')]:
  log=pd.read_csv(R/path/'epochs.csv')
  z=log.loc[log.val_loss.idxmin()]
  r.append(dict(seed=s,model=k,epoch=z.epoch,train=z.train_loss,val=z.val_loss,gap=z.val_loss-z.train_loss,accuracy=100*ok[k][:,j].mean(),home=100*(p[k][:,j]>=.5).mean()))
t=pd.DataFrame(r)
print(t.groupby('model').mean().round(5),t.groupby('model').accuracy.std())
t.to_csv(O/'training.csv',index=False)
print('home',y.mean())
print('loss15 stable changed',[(q.mean(),(l['15']-l['04'])[q].mean()) for q in (b==f,b!=f)])


rows=[]
for split in ['validation','test']:
 z=pd.read_csv(R/f'final/{split}_predictions.csv')
 for k in ['03','04','08','13A','13B','14B','15']:
  v=z[[f'{k}_{s}' for s in seeds]].values
  h=z.win.values.astype(bool)
  rows.append(dict(split=split,model=k,actual_home=h.mean(),pick_home=(v>=.5).mean(),mean_p=v.mean(),home_acc=(v[h]>=.5).mean(),away_acc=(v[~h]<.5).mean()))
t=pd.DataFrame(rows)
t.to_csv(O/'home_away.csv',index=False)
print(t.round(4).to_string(index=False))
