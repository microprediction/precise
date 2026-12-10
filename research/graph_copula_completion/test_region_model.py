import numpy as np
import torch
from region_model import RegionModel, quantize, Q

def test_model():
    rng=np.random.default_rng(12)
    regions=np.array([[0,1,2],[1,2,3]])
    cloud=rng.normal(size=(2,8,3,4,3))
    truth=rng.normal(size=(5,4,4,3))
    c,y,_=quantize(cloud,regions,truth)
    c,r,x,y=map(torch.as_tensor,(c,regions,rng.normal(size=(4,2)).astype("float32"),y))
    model=RegionModel(h=16)
    logits=model(c,r,x,y)
    assert logits.shape==(*y.shape,Q)
    loss=torch.nn.functional.cross_entropy(logits.reshape(-1,Q),y.reshape(-1))
    loss.backward()
    assert torch.isfinite(loss)
    with torch.no_grad():
        sample=model(c,r,x,n=6)
        assert sample.shape==(6,4,4,3)
        assert torch.all((sample>=0)&(sample<Q))
        torch.testing.assert_close(logits,model(c[:,torch.randperm(8)],r,x,y),atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(logits,model(c.flip(0),r.flip(0),x,y),atol=1e-5,rtol=1e-5)

if __name__=="__main__":
    test_model()
    print("smoke test passed")
