"""Exp8: content attention pooling with absolute age discount."""
import math
import torch
from torch import nn
from torch.nn.functional import softplus
from exp04 import BaseTransformer
from repeat import SEEDS, RESULTS, load_run, train


class Recency(BaseTransformer):
    def __init__(self, features, current):
        super().__init__(features, current)
        self.score = nn.Parameter(torch.zeros(64))
        self.raw_rate = nn.Parameter(torch.tensor(math.log(math.expm1(.01))))

    def pool(self, x, valid, days):
        h = self.project(x) + self.pe[:x.size(1)]
        h = h.masked_fill(~valid[..., None], 0.)
        for block in self.blocks:
            h = block(h, valid)
        h = self.norm(h).masked_fill(~valid[..., None], 0.)
        logits = (h * self.score).sum(-1)
        logits = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
        weights = logits.softmax(-1).masked_fill(~valid, 0.)
        # No renormalization: adding seven days attenuates the whole representation.
        decay = torch.exp(-softplus(self.raw_rate) * days.masked_fill(~valid, 0))
        return (h * (weights * decay)[..., None]).sum(1)

    def forward(self, x, mask, age, current):
        h = self.pool(x.flatten(0,1), mask.flatten(0,1), age.flatten(0,1))
        return self.head(torch.cat([h.reshape(len(x),-1), current], 1)).squeeze(1)


def run_seeds(cls, name, **options):
    ref = load_run('exp04_transformer')
    for seed in SEEDS:
        path = f'v2/{name}/{seed}'
        settings = dict(ref['settings'], seed=seed, **options)
        if not (RESULTS/path/'runs.jsonl').exists():
            print(path,flush=True)
            train(cls,path,settings)
        rec = load_run(path)
        assert rec['settings']==settings and rec['test']==0
        assert rec['tensor_sha256']==ref['tensor_sha256']


def check():
    torch.manual_seed(42)
    m = Recency(16,5).eval()
    x = torch.randn(3,20,16)
    mask = torch.arange(20) < torch.tensor([0,4,20])[:,None]
    age = torch.arange(40,0,-2).expand_as(mask)
    h = m.pool(x,mask,age)
    assert h[0].count_nonzero()==0 and h[1:].norm()>0
    torch.testing.assert_close(m.pool(x,mask,age+7),h*math.exp(-.07))
    torch.testing.assert_close(m.pool(x.masked_fill(~mask[...,None],99),mask,age),h)
    h.square().sum().backward()
    assert m.raw_rate.grad.abs()>0 and m.score.grad.norm()>0
    with torch.no_grad():
        m.raw_rate.fill_(-100)
        torch.testing.assert_close(m.pool(x,mask,age),m.encode(x,mask))
    print('Recency shift, gradients, padding and baseline parity passed',flush=True)


if __name__ == '__main__':
    check()
    run_seeds(Recency,'exp08_recency',pooling='content_then_exp',initial_rate=.01)
