"""Exp5: elapsed-day bias, initialized to reproduce Exp4 exactly."""
import math
import torch
from torch import nn
from exp04 import BaseTransformer
from sequence import train


class TimeTransformer(BaseTransformer):
    def __init__(self, features, current):
        super().__init__(features, current)
        self.day_bias = nn.Parameter(torch.zeros(len(self.blocks), 31, 4))

    def encode_time(self, x, mask, age):
        valid = mask.flatten(0, 1)
        days = age.flatten(0, 1)
        gap = (days[:, :, None] - days[:, None, :]).abs().clamp_max(30).long()
        h = self.project(x.flatten(0, 1)) + self.pe[:x.size(2)]
        h = h.masked_fill(~valid[..., None], 0.)
        for i, block in enumerate(self.blocks):
            z = block.norm1(h)
            att = block.attn
            b, n, width = z.shape
            def split(layer):
                return layer(z).reshape(b, n, att.heads, att.dk).transpose(1, 2)
            q, k, v = split(att.q), split(att.k), split(att.v)
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(att.dk)
            # One scalar per layer, head and absolute calendar gap (30 = 30+ days).
            scores = scores + self.day_bias[i][gap].permute(0, 3, 1, 2)
            keys = valid[:, None, None, :]
            scores = scores.masked_fill(~keys, torch.finfo(scores.dtype).min)
            weights = scores.softmax(-1).masked_fill(~keys, 0.)
            heads = att.drop(weights) @ v
            merged = heads.transpose(1, 2).reshape(b, n, width)
            h = h + block.drop(att.out(merged).masked_fill(~valid[..., None], 0.))
            h = h + block.drop(block.ffn(block.norm2(h)))
            h = h.masked_fill(~valid[..., None], 0.)
        h = self.norm(h).masked_fill(~valid[..., None], 0.)
        return h.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)

    def forward(self, x, mask, age, current):
        pooled = self.encode_time(x, mask, age)
        return self.head(torch.cat([pooled.reshape(len(x), -1), current], 1)).squeeze(1)


def check():
    torch.manual_seed(42)
    net = TimeTransformer(16,5).eval()
    torch.manual_seed(42)
    base = BaseTransformer(16,5).eval()
    x = torch.randn(2,2,20,16)
    mask = torch.arange(20) < torch.tensor([[0,1],[7,20]])[...,None]
    days = torch.arange(40,0,-2).expand_as(mask)
    c = torch.randn(2,5)
    y = net(x,mask,days,c)
    torch.testing.assert_close(y,base(x,mask,days,c))
    y.sum().backward()
    assert net.day_bias.grad.abs().sum()>0
    with torch.no_grad():
        net.day_bias[:,0,:] = 2.
        out = net(x,mask,days,c)
        assert not torch.allclose(out,y)
        torch.testing.assert_close(out,net(x.masked_fill(~mask[...,None],99),mask,days.masked_fill(~mask,500),c))
    print('Zero bias parity, gradient, padding and bias effect passed',flush=True)


if __name__ == '__main__':
    check()
    train(TimeTransformer,'exp05_time',dict(seed=42,lr=.001,batch=128,epochs=40,
          patience=6,width=64,heads=4,layers=2,hidden=128,dropout=.2,pooling='masked_mean',max_gap=30))
