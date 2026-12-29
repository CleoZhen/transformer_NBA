"""Exp3: shared two-layer LSTM."""
import torch
from torch import nn
from sequence import train


class LSTM(nn.Module):
    def __init__(self,features,current):
        super().__init__()
        self.encoder=nn.LSTM(features,64,2,batch_first=True,dropout=.2)
        self.head=nn.Sequential(nn.Linear(128+current,32),nn.ReLU(),nn.Dropout(.2),nn.Linear(32,1))

    def forward(self,x,mask,age,current):
        # Unidirectional LSTM: later padded positions cannot affect the last real state.
        states,_=self.encoder(x.flatten(0,1))
        n=mask.sum(-1).flatten()
        h=states[torch.arange(len(n),device=x.device),(n-1).clamp_min(0)]
        h=h.masked_fill((n==0)[:,None],0).reshape(len(x),128)
        return self.head(torch.cat([h,current],1)).squeeze(1)


if __name__=='__main__':
    train(LSTM,'exp03_lstm',dict(seed=42,lr=.001,batch=128,epochs=40,patience=6))
