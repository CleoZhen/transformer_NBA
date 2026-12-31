"""Exp6/7: shared encoder and team-specific softmax fusion."""
import torch
from torch import nn
from exp04 import BaseTransformer
from exp05 import TimeTransformer, check as check_time
from sequence import train

WINDOWS = (5, 10, 20)


def recent(x, mask, age, size):
    # History is chronological and right-padded. Rebase positions for each window.
    start = (mask.sum(-1) - size).clamp_min(0)
    idx = start[..., None] + torch.arange(size, device=x.device)
    return (x.gather(2, idx[..., None].expand(-1, -1, -1, x.size(-1))),
            mask.gather(2, idx), age.gather(2, idx))


class Fusion:
    def __init__(self, features, current):
        super().__init__(features, current)
        self.gate = nn.Linear(len(WINDOWS)*64, len(WINDOWS))
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x, mask, age, current):
        reps = []
        for size in WINDOWS:
            seq, valid, days = recent(x, mask, age, size)
            if isinstance(self, TimeTransformer):
                rep = self.encode_time(seq, valid, days)
            else:
                rep = self.encode(seq.flatten(0, 1), valid.flatten(0, 1))
            reps.append(rep)
        weights = self.gate(torch.cat(reps, -1)).softmax(-1)
        fused = (torch.stack(reps, 1) * weights[..., None]).sum(1)
        return self.head(torch.cat([fused.reshape(len(x), -1), current], 1)).squeeze(1)


class MultiScale(Fusion, BaseTransformer):
    pass


class Combined(Fusion, TimeTransformer):
    pass


def check():
    check_time()
    x = torch.randn(2, 2, 20, 16)
    mask = torch.arange(20) < torch.tensor([[0, 3], [12, 20]])[..., None]
    age = torch.arange(40, 0, -2).expand_as(mask)
    c = torch.randn(2, 5)
    for size in WINDOWS:
        seq, valid, days = recent(x, mask, age, size)
        for i in range(2):
            for j in range(2):
                m = mask[i,j]
                torch.testing.assert_close(seq[i,j][valid[i,j]], x[i,j][m][-size:])
                torch.testing.assert_close(days[i,j][valid[i,j]], age[i,j][m][-size:])
    torch.manual_seed(42)
    base = MultiScale(16,5).eval()
    torch.manual_seed(42)
    both = Combined(16,5).eval()
    y = both(x,mask,age,c)
    torch.testing.assert_close(y, base(x,mask,age,c))
    torch.testing.assert_close(y, both(x.masked_fill(~mask[...,None],999),mask,age,c))
    y.sum().backward()
    assert both.gate.weight.grad.abs().sum() and both.day_bias.grad.abs().sum()
    print('Checks passed', [sum(p.numel() for p in m.parameters()) for m in (base,both)], flush=True)


if __name__ == '__main__':
    check()
    settings = dict(seed=42,lr=.001,batch=128,epochs=40,patience=6,width=64,heads=4,
                    layers=2,hidden=128,dropout=.2,pooling='gated_mean',windows=list(WINDOWS))
    train(MultiScale,'exp06_multiscale',settings)
    train(Combined,'exp07_combined',dict(settings,max_gap=30))
