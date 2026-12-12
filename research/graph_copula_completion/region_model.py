"""Variable-size region graph encoder and autoregressive quantized path decoder."""
import argparse
import glob
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

Q=16

def quantize(clouds, regions, truth):
    # Shared empirical CDF per pin/time/channel; atoms retained as repeated edges.
    # Quantile binning is fit exclusively on supplied local samples.
    d,t,c=truth.shape[1:]
    edges=np.empty((d,t,c,Q-1))
    for j in range(d):
        loc=np.argwhere(regions==j)
        values=np.concatenate([clouds[a,:,b] for a,b in loc],axis=0)
        edges[j]=np.quantile(values,np.arange(1,Q)/Q,axis=0).transpose(1,2,0)
    def encode(x,e):
        return (x[...,None]>e).sum(-1).astype(np.int64)
    return encode(clouds,edges[regions][:,None]),encode(truth,edges[None]),edges

class RegionModel(nn.Module):
    def __init__(self,h=96,graph=True):
        super().__init__()
        self.graph=graph
        self.value=nn.Embedding(Q,h)
        self.channel=nn.Embedding(3,h)
        self.time=nn.Sequential(nn.Linear(1,h),nn.Tanh())
        self.position=nn.Linear(2,h)
        self.path=nn.GRU(h,h,batch_first=True)
        self.row=nn.Sequential(nn.Linear(h,h),nn.GELU(),nn.Linear(h,h))
        self.message=nn.Sequential(nn.Linear(2*h,h),nn.GELU(),nn.Linear(h,h))
        self.context=nn.Linear(2*h,h)
        self.decoder=nn.GRUCell(2*h,h)
        self.update=nn.GRUCell(h,h)
        self.head=nn.Linear(h,Q)
        self.start=nn.Parameter(torch.zeros(h))

    def encode(self,cloud,regions,xy):
        # R,N,K,T,C. Encode whole local paths, then pool jointly within each row.
        r,n,k,t,c=cloud.shape
        pos=self.position(xy)
        tm=self.time(torch.linspace(0,1,t,device=cloud.device)[:,None])
        ch=self.channel(torch.arange(c,device=cloud.device))
        e=self.value(cloud)+ch+tm[:,None,:]
        e=e.mean(-2)+pos[regions][:,None,:,None,:]
        _,h=self.path(e.reshape(r*n*k,t,-1))
        v=h[0].reshape(r,n,k,-1)
        local=self.row(v.mean(2)).mean(1)
        # Preserve pin-specific local summaries as well as joint region context.
        pin=v.mean(1)
        inc=F.one_hot(regions,num_classes=len(xy)).float().sum(1)
        adj=inc@inc.T
        adj=adj-torch.diag_embed(adj.diagonal())
        for _ in range(3):
            if self.graph:
                msg=adj@local/adj.sum(1,keepdim=True).clamp_min(1)
            else:
                msg=local.mean(0,keepdim=True).expand_as(local)
            local=local+self.message(torch.cat((local,msg),-1))
        p=self.context(torch.cat((pin,local[:,None,:].expand_as(pin)),-1))
        out=p.new_zeros(len(xy),p.shape[-1])
        out.index_add_(0,regions.flatten(),p.flatten(0,1))
        return out/inc.sum(0)[:,None].clamp_min(1),tm,ch

    def forward(self,cloud,regions,xy,truth=None,n=32):
        ctx,tm,ch=self.encode(cloud,regions,xy)
        d,t,c=len(xy),len(tm),len(ch)
        n=len(truth) if truth is not None else n
        state=self.start.expand(n,-1)
        outputs=[]
        # Time-major ordering: one coherent joint path per decoder state.
        for a in range(t):
            for j in range(d):
                for b in range(c):
                    inp=torch.cat((ctx[j],tm[a]+ch[b])).expand(n,-1)
                    state=self.decoder(inp,state)
                    logits=self.head(state)
                    token=truth[:,j,a,b] if truth is not None else torch.multinomial(logits.softmax(-1),1).flatten()
                    outputs.append(logits if truth is not None else token)
                    state=self.update(self.value(token),state)
        if truth is not None:
            return torch.stack(outputs,1).reshape(n,t,d,c,Q).transpose(1,2)
        return torch.stack(outputs,1).reshape(n,t,d,c).transpose(1,2)

def load(path,device):
    with np.load(path) as f:
        cloud,y,_=quantize(f["clouds"],f["regions"],f["truth"])
        xy=f["pin_starts"]
        xy=(xy-xy.mean(0))/max(xy.std(),1)
        return tuple(torch.as_tensor(x,device=device) for x in (cloud,f["regions"],xy.astype("float32"),y))

def score(model,files,device):
    model.eval()
    vals=[]
    with torch.no_grad():
        for path in files:
            c,r,x,y=load(path,device)
            logits=model(c,r,x,y)
            vals.append(F.cross_entropy(logits.reshape(-1,Q),y.reshape(-1)).item())
    return float(np.mean(vals))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--train",required=True,help="glob of training npz episodes")
    p.add_argument("--test",required=True,help="glob of held-out npz episodes")
    p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--device",default="cpu")
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    train=sorted(glob.glob(args.train)); test=sorted(glob.glob(args.test))
    if not train or not test or set(train)&set(test):
        raise ValueError("Need nonempty disjoint train/test files")
    for graph in (True,False):
        torch.manual_seed(args.seed)
        rng=np.random.default_rng(args.seed)
        model=RegionModel(graph=graph).to(args.device)
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        for epoch in range(args.epochs):
            model.train()
            for path in rng.permutation(train):
                c,r,x,y=load(path,args.device)
                loss=F.cross_entropy(model(c,r,x,y).reshape(-1,Q),y.reshape(-1))
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
            print(dict(graph=graph,epoch=epoch,test_nll=score(model,test,args.device)),flush=True)
        torch.save(model.state_dict(),f"region_graph_{graph}.pt")

if __name__=="__main__":
    main()
