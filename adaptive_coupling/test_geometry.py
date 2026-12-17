"""Small synthetic tests. These require no CIFAR images or checkpoint."""
import numpy as np
from geometry_cifar100 import experiment as ex


def test_projection():
    rng = np.random.default_rng(123)
    z = rng.normal(size=(500,4,2))
    target = rng.normal(size=(3,500,4,2))
    r = np.array([.01,.2,.5,.85])
    W = np.array([[1,1],[1,-1]])[None]*np.sqrt(np.stack((1+r,1-r),1)[:,None,:]/2)
    iid,nest,disj,switch = ex.project(z,target,W,r)
    def risk(law):
        a,b,h = np.moveaxis(law,-1,0)
        assert np.all((h>=-1e-10)&(h<=np.minimum(a,b)+1e-10)&(h>=a+b-1-1e-10))
        y = (W@z[...,None])[...,0]
        beta = np.stack([a*y[...,0]-r*h*y[...,1],b*y[...,1]-r*h*y[...,0]],-1)
        beta /= (1-r*r*h*h/np.where(a*b>0,a*b,1))[...,None]
        return ((target-(W.transpose(0,2,1)@beta[...,None])[...,0])**2).sum(-1)
    ind,nested,disjoint = list(map(risk,(iid,nest,disj)))
    assert np.max(nested-ind)<1e-9
    assert np.max(np.where(switch,disjoint,nested)-np.minimum(nested,disjoint))<1e-9
    for _ in range(30):
        a,b = rng.uniform(size=(2,)+ind.shape)
        q = np.stack([a,b,a*b],-1)
        assert np.max(ind-risk(q))<1e-9


def test_end_to_end():
    rng = np.random.default_rng(42)
    for n in (500,2000):
        x = rng.normal(size=(n+400,128))
        x[:,1:8:2]+=.7*x[:,0:8:2]
        y = np.eye(100)[(x[:,:100]+rng.normal(size=(n+400,100))).argmax(1)]
        d = ex.train_draw(x[:n],y[:n],True)
        r = ex.evaluate(d,ex.moments(x[n:],y[n:]))
        print(n,d["best"],d["switched"])
        assert np.isfinite(r["mse"]).all()


if __name__=="__main__":
    with ex.threadpool_limits(1):
        test_projection()
        for ex.POOL_RATES in [False,True]:
            test_end_to_end()
        print("all checks passed")
