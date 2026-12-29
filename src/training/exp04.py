"""Exp4: shared Transformer encoder for pregame NBA prediction."""
import math
import torch
from torch import nn
from sequence import train


def sinusoidal_positions(length, width):
    positions = torch.arange(length, dtype=torch.float32)[:, None]
    frequencies = torch.exp(-math.log(10000) * torch.arange(0, width, 2) / width)
    angles = positions * frequencies
    pe = torch.zeros(length, width)
    pe[:, 0::2] = angles.sin()
    pe[:, 1::2] = angles.cos()
    return pe


class SelfAttention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        assert width % heads == 0
        self.heads, self.dk = heads, width // heads
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, valid):
        batch, steps, width = x.shape

        def split(projection):
            # [teams, games, width] -> [teams, heads, games, dk]
            return projection(x).reshape(batch, steps, self.heads, self.dk).transpose(1, 2)

        q, k, v = split(self.q), split(self.k), split(self.v)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.dk)
        keys = valid[:, None, None, :]
        # Finite minimum avoids NaNs when the team has no games yet.
        scores = scores.masked_fill(~keys, torch.finfo(scores.dtype).min)
        weights = scores.softmax(-1).masked_fill(~keys, 0.)
        heads = self.drop(weights) @ v
        merged = heads.transpose(1, 2).reshape(batch, steps, width)
        return self.out(merged).masked_fill(~valid[..., None], 0.)


class Block(nn.Module):
    def __init__(self, width, heads, hidden, dropout):
        super().__init__()
        self.attn = SelfAttention(width, heads, dropout)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, valid):
        x = x + self.drop(self.attn(self.norm1(x), valid))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x.masked_fill(~valid[..., None], 0.)


class BaseTransformer(nn.Module):
    def __init__(self, features, current, width=64, heads=4, layers=2, hidden=128, dropout=.2):
        super().__init__()
        self.project = nn.Linear(features, width)
        self.register_buffer('pe', sinusoidal_positions(64, width))
        self.blocks = nn.ModuleList(Block(width, heads, hidden, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Sequential(nn.Linear(2*width+current,32), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(32,1))

    def encode(self, x, valid):
        x = self.project(x) + self.pe[:x.size(1)]
        x = x.masked_fill(~valid[..., None], 0.)
        for block in self.blocks:
            x = block(x, valid)
        # Use only actual games. Empty histories get an exact zero vector.
        x = self.norm(x).masked_fill(~valid[..., None], 0.)
        return x.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)

    def forward(self, x, mask, age, current):
        # All tokens predate tipoff. Exp4 deliberately ignores calendar age.
        h = self.encode(x.flatten(0,1), mask.flatten(0,1)).reshape(len(x), -1)
        return self.head(torch.cat([h,current], dim=1)).squeeze(1)


def check():
    torch.manual_seed(42)
    model = BaseTransformer(16,5).eval()
    x = torch.randn(3,2,20,16)
    mask = torch.arange(20) < torch.tensor([[0,0],[1,7],[20,19]])[...,None]
    c = torch.randn(3,5)
    y = model(x,mask,None,c)
    assert y.shape == (3,) and torch.isfinite(y).all()
    torch.testing.assert_close(y,model(x.masked_fill(~mask[...,None],999.),mask,None,c))
    assert model.encode(x[0],mask[0]).count_nonzero()==0
    torch.testing.assert_close(model.encode(x[1,1:2],mask[1,1:2]),
                               model.encode(x[1,1:2,:7],mask[1,1:2,:7]),atol=1e-6,rtol=1e-5)
    y.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print('Checks passed. Parameters:', sum(p.numel() for p in model.parameters()),flush=True)


if __name__ == '__main__':
    check()
    train(BaseTransformer,'exp04_transformer',dict(seed=42,lr=.001,batch=128,epochs=40,
          patience=6,width=64,heads=4,layers=2,hidden=128,dropout=.2,pooling='masked_mean'))
