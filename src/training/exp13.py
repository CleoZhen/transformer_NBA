import hashlib
import torch
import sequence as s
from exp08 import Recency, run_seeds
from summarize_seeds import audit
from repeat import load_run

class Content(Recency):
    def __init__(self,*args):
        super().__init__(*args)
        self.raw_rate.requires_grad_(False).fill_(-100.)

class Decay(Recency):
    def __init__(self,*args):
        super().__init__(*args)
        self.score.requires_grad_(False).zero_()

if __name__=='__main__':
    previous=audit()
    data=s.samples()
    digest=hashlib.sha256()
    for t in data[2]:
        digest.update(t.numpy().tobytes())
    assert digest.hexdigest()==load_run('exp04_transformer')['tensor_sha256']
    print('Audit OK',len(previous),digest.hexdigest())
    s.samples=lambda:data
    run_seeds(Content,'exp13a_content',pooling='content')
    run_seeds(Decay,'exp13b_decay',pooling='mean_decay',initial_rate=.01)
