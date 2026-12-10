"""Generate a reproducible bowling completion episode; no row alignment."""
import argparse
import numpy as np
from bowling_physics import PIN_STARTS, decode, simulate_throw

def episode(seed=42, n=16, target=16, stride=16):
    rng=np.random.default_rng(seed)
    xy=np.asarray(PIN_STARTS)
    # Overlapping spatial neighborhoods; each pin is included in its own region.
    dist=((xy[:,None]-xy[None,:])**2).sum(-1)
    centers=np.arange(0,len(xy),7)
    regions=[np.argsort(dist[c])[:20] for c in centers]
    covered=set(np.concatenate(regions))
    for c in sorted(set(range(len(xy)))-covered):
        regions.append(np.argsort(dist[c])[:20])
    regions=np.stack(regions)
    # Vary the throw distribution between episodes.
    center=rng.uniform(.2,.8,4)
    scale=rng.uniform(.03,.2,4)
    times=np.arange(0,321,stride)
    def draw(size):
        out=[]
        for _ in range(size):
            u=np.clip(center+scale*rng.standard_normal(4),0,1)
            _,_,_,path=simulate_throw(decode(u),return_paths=True)
            a=np.asarray(path)
            a=a[np.minimum(times,len(a)-1)]
            a[:,:,:2]-=xy[None,:,:]
            out.append(a.transpose(1,0,2))
        return np.stack(out)
    # Independently simulated throws for every margin and target.
    clouds=np.stack([draw(n)[:,s] for s in regions])
    truth=draw(target)
    return dict(clouds=clouds,regions=regions,truth=truth,times=times,pin_starts=xy)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--samples",type=int,default=16)
    p.add_argument("--target",type=int,default=16)
    p.add_argument("--output",default="bowling_episode.npz")
    a=p.parse_args()
    np.savez_compressed(a.output,**episode(a.seed,a.samples,a.target))
