"""Exp16. Expanding windows on the training prefix only."""
import copy, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sequence import ROOT,N,CFG
from exp04 import BaseTransformer
from exp03 import LSTM
from exp14_15 import season_data
from review import metrics

OUT=ROOT/'results/exp16'
OUT.mkdir(exist_ok=True)
choices={'base':(20,64,2,'mean'),'short':(10,64,2,'mean'),'long':(40,64,2,'mean'),
         'small':(20,32,1,'mean'),'last':(20,64,2,'last')}
device='cuda' if torch.cuda.is_available() else 'cpu'


def fold(year):
    def read(name,n=N):
        return pd.read_csv(ROOT/f'data/processed/{name}.csv',nrows=n,dtype={'game_id':str})
    g=read('pregame').merge(read('labels'),on='game_id',validate='1:1')
    d=read('team_features',2*N)
    assert g.split.eq('train').all() and d.split.eq('train').all()
    g=g[g.season<=year].copy()
    d=d[d.season<=year].sort_values(['team_id','season','game_date']).reset_index(drop=True)
    assert set(g.game_id)==set(d.game_id) and len(d)==2*len(g)
    a=int((g.season<year-1).sum())
    b=int((g.season<year).sum())
    assert g.season.is_monotonic_increasing and 0<a<b<len(g)
    assert g.game_date.iloc[:a].max()<g.game_date.iloc[a:b].min() and g.game_date.iloc[a:b].max()<g.game_date.iloc[b:].min()
    def scale(df,cols):
        v=df[cols].to_numpy(float)
        t=v[df.season<year-1]
        return np.nan_to_num((v-np.nanmean(t,0))/np.nanstd(t,0)).astype('float32')
    x=scale(d,CFG['selected_history'])
    c=scale(g,CFG['selected_current'])
    idx=pd.Series(d.index,index=pd.MultiIndex.from_frame(d[['game_id','team_id']]))
    pos=np.stack([idx.loc[pd.MultiIndex.from_arrays([g.game_id,g[k]])].to_numpy() for k in ['team_id','opponent_id']],1)
    count=d.groupby(['team_id','season']).cumcount().to_numpy()[pos]
    days=pd.to_datetime(d.game_date).to_numpy().astype('datetime64[D]').astype(int)
    cache={}
    def batch(w):
        if w not in cache:
            n=count.clip(max=w)
            valid=np.arange(w)<n[...,None]
            ix=np.where(valid,(pos-n)[...,None]+np.arange(w),0)
            age=np.where(valid,days[pos][...,None]-days[ix],0)
            assert (age[valid]>0).all()
            for col in ['team_id','season']:
                z=d[col].to_numpy()
                assert (z[ix][valid]==np.broadcast_to(z[pos][...,None],ix.shape)[valid]).all()
            cache[w]=[torch.as_tensor(t,device=device) for t in (x[ix]*valid[...,None],valid,age,c,g.win.to_numpy('float32'))]
        return cache[w]
    return g,a,b,batch


class Variant(BaseTransformer):
    def __init__(self,cfg,time=False,season=False):
        _,w,l,self.mode=cfg
        super().__init__(16,5,width=w,layers=l,hidden=2*w)
        self.time=time
        self.extra=season
        if time:
            self.score=nn.Parameter(torch.zeros(w))
            self.rate=nn.Parameter(torch.tensor(math.log(math.expm1(.01))))
        if season:
            self.season=nn.Sequential(nn.Linear(5,8),nn.GELU(),nn.Linear(8,w))
            self.gate=nn.Linear(5,1)

    def forward(self,x,mask,age,c):
        m=mask.flatten(0,1)
        h=self.project(x.flatten(0,1))+self.pe[:x.size(2)]
        h=h.masked_fill(~m[...,None],0.)
        for layer in self.blocks:
            h=layer(h,m)
        h=self.norm(h).masked_fill(~m[...,None],0.)
        if self.time:
            score=(h*self.score).sum(-1).masked_fill(~m,torch.finfo(h.dtype).min)
            wt=score.softmax(-1).masked_fill(~m,0.)*torch.exp(-nn.functional.softplus(self.rate)*age.flatten(0,1))
            h=(h*wt[...,None]).sum(1)
        elif self.mode=='last':
            h=h[torch.arange(len(h),device=h.device),(m.sum(1)-1).clamp_min(0)]
        else:
            h=h.sum(1)/m.sum(1,keepdim=True).clamp_min(1)
        if self.extra:
            z=c[:,5:].reshape(-1,5)
            h=h+self.gate(z).sigmoid()*m.any(1,keepdim=True)*(self.season(z)-h)
        return self.head(torch.cat([h.reshape(len(x),-1),c[:,:5]],1)).squeeze(1)


def run(data,stage,year,seed,name,config,extra=None):
    path=OUT/stage/str(year)/str(seed)/name
    path.mkdir(parents=True,exist_ok=True)
    done=path/'result.json'
    if done.exists():
        return json.loads(done.read_text())
    g,a,b,batch=data
    x,m,age,c,y=batch(config[0])
    if extra is not None: c=extra
    torch.manual_seed(seed)
    net=(LSTM(16,5) if name=='lstm' else Variant(config,name in ('time','full'),extra is not None)).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    loss=nn.BCEWithLogitsLoss()
    best=float('inf')
    logs=[]
    def forward(i):
        return net(x[i],m[i],age[i],c[i])
    for epoch in range(1,41):
        net.train()
        total=torch.zeros((),device=device)
        for i in torch.randperm(a,device=device).split(128):
            opt.zero_grad(set_to_none=True)
            z=loss(forward(i),y[i])
            z.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            total+=z.detach()*len(i)
        net.eval()
        with torch.no_grad():
            v=loss(forward(slice(a,b)),y[a:b]).item()
        logs.append([epoch,total.item()/a,v])
        if v<best:
            best,chosen,state=v,epoch,copy.deepcopy(net.state_dict())
        if epoch-chosen>=6: break
    net.load_state_dict(state)
    with torch.no_grad():
        p=forward(slice(b,None)).sigmoid().cpu().numpy().astype(float)
    t=g.iloc[b:][['game_id','win']].copy()
    t['p_home']=p
    t.to_csv(path/'predictions.csv',index=False)
    pd.DataFrame(logs,columns=['epoch','train','stop']).to_csv(path/'epochs.csv',index=False)
    torch.save(state,path/'best.pt')
    result=dict(stage=stage,year=year,seed=seed,model=name,config=list(config),train=a,stop=b-a,n=len(t),epoch=chosen,params=sum(t.numel() for t in net.parameters()),**metrics(t.win,p))
    done.write_text(json.dumps(result))
    print(year,seed,name,chosen,round(result['accuracy'],4),round(result['log_loss'],5),flush=True)
    return result


if __name__=='__main__':
    rows=[]
    for year in (2020,2021):
        data=fold(year)
        for name,cfg in choices.items():
            rows.append(run(data,'screen',year,42,name,cfg))
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'screen.csv',index=False)
    scores=t.groupby('model').log_loss.mean().sort_values()
    print(scores,flush=True)
    (OUT/'choice.txt').write_text(scores.index[0])
