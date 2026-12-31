"""Exp18: fixed small-architecture repeat evaluation, no test-based tuning."""
from exp16 import Variant,choices
from exp14_15 import season_data
from repeat import RESULTS,SEEDS,load_run
import sequence as s

OUT=RESULTS/'exp18'
names=['small','time','season','full']

def build(name):
    return Variant(choices['small'],name in ('time','full'),name in ('season','full'))

def train_all():
    base=s.samples()
    extended=season_data(base)
    for name in names:
        data=extended if name in ('season','full') else base
        s.samples=lambda:data
        def factory(features,current):
            assert features==16 and current==data[2][3].shape[1]
            return build(name)
        for seed in SEEDS:
            path=f'exp18/{name}/{seed}'
            cfg=dict(seed=seed,lr=.001,batch=128,epochs=40,patience=6,width=32,heads=4,
                     layers=1,hidden=64,dropout=.2,variant=name,window=20)
            if not (RESULTS/path/'runs.jsonl').exists():
                print(path,flush=True)
                s.train(factory,path,cfg)
            rec=load_run(path)
            ref='planned/exp14a/42' if data is extended else 'exp04_transformer'
            assert rec['settings']==cfg and rec['tensor_sha256']==load_run(ref)['tensor_sha256']
            assert rec['test']==0

if __name__=='__main__':
    train_all()
