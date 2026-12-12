"""Experimental graph-conditioned quantized copula completion. Optional PyTorch."""
import argparse
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

D, Q = 7, 8
REGIONS = [[0,1,2], [2,3,4], [4,5,6]]
# Each region is a noisy modular addition mechanism, with uniform marginals.
def episode(rng, n=128, target=64):
    signs = rng.choice([-1,1], (3,2))
    noise = rng.uniform(.02,.25,3)
    def draw(size):
        x = rng.integers(Q,size=(size,D))
        for i in range(3):
            a,b,c=REGIONS[i]
            x[:,c]=(signs[i,0]*x[:,a]+signs[i,1]*x[:,b])%Q
            bad=rng.random(size)<noise[i]
            x[bad,c]=rng.integers(Q,size=bad.sum())
        return x
    clouds=np.stack([draw(n)[:,s] for s in REGIONS])
    return torch.tensor(clouds),torch.tensor(draw(target))

class Model(nn.Module):
    def __init__(self, graph=True, h=64):
        super().__init__()
        self.graph=graph
        self.emb=nn.Embedding(Q,h)
        self.row=nn.Sequential(nn.Linear(3*h,h),nn.GELU(),nn.Linear(h,h))
        self.msg=nn.Sequential(nn.Linear(2*h,h),nn.GELU(),nn.Linear(h,h))
        self.init=nn.Linear(3*h,h)
        self.gru=nn.GRUCell(h,h)
        self.head=nn.Linear(h,Q)
        self.pos=nn.Embedding(D,h)
        self.register_buffer("adj",torch.tensor([[0.,1.,0.],[1.,0.,1.],[0.,1.,0.]]))
    def context(self,cloud):
        # cloud: batch, region, independent sample, local coordinate
        v=self.row(self.emb(cloud).flatten(-2)).mean(-2)
        if self.graph:
            for _ in range(3):
                m=self.adj@v / self.adj.sum(-1,keepdim=True)
                v=v+self.msg(torch.cat([v,m],-1))
        else:
            for _ in range(3):
                m=v.mean(1,keepdim=True).expand_as(v)
                v=v+self.msg(torch.cat([v,m],-1))
        return self.init(v.flatten(1))
    def forward(self,cloud,y):
        b,n,d=y.shape
        state=self.context(cloud)[:,None,:].expand(-1,n,-1).reshape(b*n,-1)
        logits=[]
        for j in range(d):
            state=self.gru(self.pos.weight[j].expand(b*n,-1),state)
            logits.append(self.head(state).reshape(b,n,Q))
            state=self.gru(self.emb(y[:,:,j].reshape(-1)),state)
        return torch.stack(logits,2)
    @torch.no_grad()
    def sample(self,cloud,n):
        b=cloud.shape[0]
        state=self.context(cloud)[:,None,:].expand(-1,n,-1).reshape(b*n,-1)
        xs=[]
        for j in range(D):
            state=self.gru(self.pos.weight[j].expand(b*n,-1),state)
            x=torch.multinomial(self.head(state).softmax(-1),1).squeeze(-1)
            xs.append(x.reshape(b,n))
            state=self.gru(self.emb(x),state)
        return torch.stack(xs,-1)

def batch(rng,b):
    c,y=zip(*(episode(rng) for _ in range(b)))
    return torch.stack(c),torch.stack(y)

def histogram(x,s):
    a=x[:,s].numpy()
    idx=a[:,0]*Q**2+a[:,1]*Q+a[:,2]
    return np.bincount(idx,minlength=Q**3)/len(a)

def run(steps,seed):
    torch.set_num_threads(1)
    test=batch(np.random.default_rng(seed+10000),64)
    for graph in (True,False):
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        model=Model(graph)
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        for _ in range(steps):
            c,y=batch(rng,16)
            loss=F.cross_entropy(model(c,y).reshape(-1,Q),y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        c,y=test
        with torch.no_grad():
            nll=F.cross_entropy(model(c,y).reshape(-1,Q),y.reshape(-1)).item()
            sim=model.sample(c,2048)
        tv=np.mean([.5*np.abs(histogram(sim[i],s)-histogram(c[i,j],list(range(3)))).sum()
                    for i in range(len(c)) for j,s in enumerate(REGIONS)])
        print(dict(graph=graph,nll_per_coordinate=nll,empirical_margin_tv=float(tv),
                   independent_uniform_nll=float(np.log(Q))))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    run(a.steps,a.seed)
