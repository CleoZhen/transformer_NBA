"""Season-to-date ablations. All season features exclude the current game."""
import numpy as np
import pandas as pd
import torch
from torch import nn
import sequence as s
from exp04 import BaseTransformer
from exp08 import Recency
from exp03 import LSTM
from repeat import SEEDS, RESULTS, load_run


def season_data(base):
    games,stats,ts=base
    d=pd.read_csv(s.ROOT/'data/processed/team_features.csv',dtype={'game_id':str},
                  nrows=None if len(games)>s.N+s.V else 2*len(games)).sort_values(['team_id','season','game_date'])
    assert set(d.loc[d.target_ok,'game_id'])==set(games.game_id)
    by=d.groupby(['team_id','season'])
    assert (by.game_date.shift().fillna('')<d.game_date).all()
    n=by.cumcount()
    cols=['win','off_rating','def_rating']
    assert d[cols].notna().all().all()
    prior=by[cols].shift().fillna(0).groupby([d.team_id,d.season]).cumsum()
    # Fixed neutral prior avoids estimating anything on validation or test rows.
    f=(prior+np.array([5.,1100.,1100.])).div(n+10,axis=0)
    f['net']=f.off_rating-f.def_rating
    f['count']=n
    assert (f.loc[n==0,'win']==.5).all()
    # Cross-check against independent prefix sums for every team-season.
    for _,a in by:
        np.testing.assert_allclose(prior.loc[a.index],a[cols].cumsum().shift().fillna(0),atol=1e-7)
    train=f[d.split.eq('train')]
    mean,std=train.mean(),train.std(ddof=0)
    z=(f-mean)/std
    z.index=pd.MultiIndex.from_frame(d[['game_id','team_id']])
    parts=[z.loc[pd.MultiIndex.from_arrays([games.game_id,games[k]])].to_numpy('float32')
           for k in ['team_id','opponent_id']]
    extra=torch.from_numpy(np.concatenate(parts,axis=1))
    assert torch.isfinite(extra).all()
    meta=dict(stats,season=dict(columns=list(f),mean=mean.tolist(),std=std.tolist()))
    return games,meta,[*ts[:3],torch.cat([ts[3],extra],1),ts[4]]


class Concat(BaseTransformer):
    """The inherited head sees five schedule features and two vectors of five."""
    pass


class Fusion:
    def __init__(self,features,current):
        assert current==15
        super().__init__(features,5)
        self.season=nn.Sequential(nn.Linear(5,8),nn.GELU(),nn.Linear(8,64))
        self.gate=nn.Linear(5,1)

    def forward(self,x,mask,age,current):
        z=current[:,5:].reshape(-1,5)
        seq=x.flatten(0,1)
        valid=mask.flatten(0,1)
        if isinstance(self,Recency):
            h=self.pool(seq,valid,age.flatten(0,1))
        else:
            h=self.encode(seq,valid)
        w=self.gate(z).sigmoid()*valid.any(1,keepdim=True)
        h=h+w*(self.season(z)-h)
        return self.head(torch.cat([h.reshape(len(x),-1),current[:,:5]],1)).squeeze(1)


class Season(Fusion,BaseTransformer):
    pass


class Full(Fusion,Recency):
    pass


def main():
    base=s.samples()
    expanded=season_data(base)
    print('Season prefix checks passed',expanded[2][3].shape)
    for name,cls in [('exp14a',Concat),('exp14b',Season),('exp15',Full),('exp03',LSTM)]:
        data=base if cls==LSTM else expanded
        s.samples=lambda:data
        settings=load_run('exp03_lstm' if cls==LSTM else 'exp04_transformer')['settings'].copy()
        if cls!=LSTM:
            settings.update(season_branch=name,prior_games=10)
        if cls==Full:
            settings.update(pooling='content_then_exp',initial_rate=.01)
        for seed in SEEDS:
            if cls==LSTM and seed==42:
                continue
            folder=f'planned/{name}/{seed}'
            cfg=dict(settings,seed=seed)
            if not (RESULTS/folder/'runs.jsonl').exists():
                print(folder,flush=True)
                s.train(cls,folder,cfg)
            assert load_run(folder)['settings']==cfg


if __name__=='__main__':
    main()

