"""Shared sequence inputs and training loop for NBA models."""
from pathlib import Path
import json, hashlib, platform, datetime
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, log_loss, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
CFG = json.loads((ROOT/'configs/features.json').read_text())
N, V, W = 15428, 1230, 20


def samples():
    def read(name,n=N+V):
        return pd.read_csv(ROOT/f'data/processed/{name}.csv',nrows=n,dtype={'game_id':str})
    d=read('team_features',2*(N+V))
    games=read('pregame').merge(read('labels'),on='game_id',validate='1:1')
    assert games.split.tolist()==['train']*N+['validation']*V
    assert d.split.isin(['train','validation']).all() and set(d.game_id)==set(games.game_id)
    for folder in ['exp01_elo','exp02_xgboost']:
        ref=pd.read_csv(ROOT/'results'/folder/'predictions.csv',dtype={'game_id':str})
        for a,b in zip(['game_id','home_id','away_id','actual'],['game_id','team_id','opponent_id','win']):
            assert np.array_equal(ref[a],games[b].iloc[N:])
    d=d.sort_values(['team_id','season','game_date']).reset_index(drop=True)
    stats={}
    def scale(frame,cols,key):
        x=frame[cols].to_numpy(float)
        train=x[frame.split.eq('train')]
        m,s=np.nanmean(train,0),np.nanstd(train,0)
        assert (s>0).all()
        stats[key]=dict(columns=cols,mean=m.tolist(),std=s.tolist())
        return np.nan_to_num((x-m)/s).astype('float32')
    history=scale(d,CFG['selected_history'],'history')
    current=scale(games,CFG['selected_current'],'current')
    # Locate each side's target row in team-season order. Right padding never precedes a valid step.
    idx=pd.Series(d.index,index=pd.MultiIndex.from_frame(d[['game_id','team_id']]))
    pos=np.stack([idx.loc[pd.MultiIndex.from_arrays([games.game_id,games[k]])].to_numpy()
                  for k in ['team_id','opponent_id']],axis=1)
    lengths=np.minimum(W,d.groupby(['team_id','season']).cumcount().to_numpy()[pos])
    mask=np.arange(W)<lengths[...,None]
    rows=np.where(mask,(pos-lengths)[...,None]+np.arange(W),0)
    days=pd.to_datetime(d.game_date).to_numpy().astype('datetime64[D]').astype(int)
    age=np.where(mask,days[pos][...,None]-days[rows],0)
    assert (age[mask]>0).all()
    for col in ['season','team_id']:
        v=d[col].to_numpy()
        assert ((v[rows]==v[pos][...,None])|~mask).all()
    x=history[rows]*mask[...,None]
    return games,stats,[torch.from_numpy(a) for a in (x,mask,age,current,games.win.to_numpy('float32'))]


def train(factory,folder,settings):
    seed=settings['seed']
    torch.manual_seed(seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    out=ROOT/'results'/folder
    out.mkdir(exist_ok=True,parents=True)
    games,stats,tensors=samples()
    digest=hashlib.sha256()
    for t in tensors:
        digest.update(t.numpy().tobytes())
    x,mask,age,c,y=[t.to(device) for t in tensors]
    model=factory(x.size(-1),c.size(-1)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=settings['lr'],weight_decay=0.01)
    lossfn=nn.BCEWithLogitsLoss()
    best=float('inf')
    logs=[]
    def forward(i):
        return model(x[i],mask[i],age[i],c[i])
    print(device, x.shape, flush=True)
    for epoch in range(1,settings['epochs']+1):
        model.train()
        total=torch.zeros((),device=device)
        for i in torch.randperm(N,device=device).split(settings['batch']):
            opt.zero_grad(set_to_none=True)
            loss=lossfn(forward(i),y[i])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total+=loss.detach()*len(i)
        model.eval()
        with torch.no_grad():
            logits=forward(slice(N,None))
            score=lossfn(logits,y[N:]).item()
        logs.append(dict(epoch=epoch,train_loss=total.item()/N,val_loss=score))
        print(epoch,round(score,6),flush=True)
        if score<best:
            best,chosen=score,epoch
            torch.save(dict(state=model.state_dict(),stats=stats,settings=settings,window=W,epoch=epoch),out/'best.pt')
        if epoch-chosen>=settings['patience']:
            break
    pd.DataFrame(logs).to_csv(out/'epochs.csv',index=False)
    model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True)['state'])
    with torch.no_grad():
        p=forward(slice(N,None)).sigmoid().cpu().numpy().astype(float)
    val=games.iloc[N:]
    a=val.win.to_numpy()
    pred=(p>=.5).astype(int)
    metrics=dict(model=folder,split='validation',n=len(a),correct=int((a==pred).sum()),
                 accuracy=accuracy_score(a,pred),f1=f1_score(a,pred),auc=roc_auc_score(a,p),log_loss=log_loss(a,p))
    assert abs(best-metrics['log_loss'])<1e-5
    res=val[['game_id','game_date','team_id','opponent_id']].copy()
    res.columns=['game_id','date','home_id','away_id']
    res.assign(p_home=p,prediction=pred,actual=a,correct=(pred==a).astype(int)).to_csv(out/'predictions.csv',index=False)
    pd.DataFrame([metrics]).to_csv(out/'metrics.csv',index=False)
    record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),settings=settings,
        gpu=torch.cuda.get_device_name() if device=='cuda' else 'cpu',python=platform.python_version(),
        torch=torch.__version__,cuda=torch.version.cuda,train=N,test=0,window=W,threshold=.5,
        best_epoch=chosen,epochs=len(logs),matrix=confusion_matrix(a,pred).tolist(),metrics=metrics,
        tensor_sha256=digest.hexdigest(),hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest()
        for f in [Path(__file__),Path(__import__('inspect').getfile(factory)),ROOT/'configs/features.json',out/'best.pt',out/'predictions.csv']})
    with (out/'runs.jsonl').open('a') as f:
        f.write(json.dumps(record)+'\n')
    print(metrics,chosen,record['matrix'])
