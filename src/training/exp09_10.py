"""Exp9/10: feature-wise correction to long-term form using recent deviations."""
import torch
from torch import nn
from exp04 import BaseTransformer
from exp06_07 import recent
from exp08 import Recency, run_seeds


class TrendMixin:
    def __init__(self, features, current):
        super().__init__(features,current)
        self.trend_gate = nn.Linear(128,64)
        nn.init.zeros_(self.trend_gate.weight)
        nn.init.constant_(self.trend_gate.bias,-2.)

    def representation(self, x, mask, age):
        if isinstance(self, Recency):
            return self.pool(x.flatten(0,1),mask.flatten(0,1),age.flatten(0,1))
        return self.encode(x.flatten(0,1),mask.flatten(0,1))

    def forward(self, x, mask, age, current):
        long = self.representation(x,mask,age)
        short = self.representation(*recent(x,mask,age,5))
        # Identical histories offer no trend. Suppress stochastic dropout differences too.
        diff = (short-long).masked_fill((mask.sum(-1).flatten()<=5)[:,None],0.)
        gate = self.trend_gate(torch.cat([long,diff],1)).sigmoid()
        h = long + gate*diff
        return self.head(torch.cat([h.reshape(len(x),-1),current],1)).squeeze(1)


class Trend(TrendMixin,BaseTransformer):
    pass


class CombinedV2(TrendMixin,Recency):
    pass


def check():
    x = torch.randn(3,2,20,16)
    mask = torch.arange(20)<torch.tensor([[0,5],[6,14],[20,20]])[...,None]
    age = torch.arange(40,0,-2).expand_as(mask)
    current = torch.randn(3,5)
    for cls,parent in [(Trend,BaseTransformer),(CombinedV2,Recency)]:
        torch.manual_seed(42)
        m = cls(16,5).eval()
        torch.manual_seed(42)
        base = parent(16,5).eval()
        y = m(x,mask,age,current)
        ref = base(x,mask,age,current)
        torch.testing.assert_close(y[0],ref[0])
        assert not torch.allclose(y[1:],ref[1:])
        torch.testing.assert_close(y,m(x.masked_fill(~mask[...,None],99),mask,age,current))
        y.sum().backward()
        assert m.trend_gate.weight.grad.norm()>0
        if cls is CombinedV2:
            assert m.raw_rate.grad.abs()>0 and m.score.grad.norm()>0
        with torch.no_grad():
            m.trend_gate.bias.fill_(-100)
            torch.testing.assert_close(m(x,mask,age,current),ref)
    print('Trend checks passed',flush=True)


if __name__ == '__main__':
    check()
    opts = dict(windows=[5,20],gate='featurewise',initial_gate_bias=-2.)
    run_seeds(Trend,'exp09_trend',**opts)
    run_seeds(CombinedV2,'exp10_combined',pooling='content_then_exp',initial_rate=.01,**opts)
