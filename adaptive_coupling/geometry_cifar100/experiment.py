"""CIFAR-100 frozen-feature experiment. See the sibling protocol for estimands."""

import hashlib
import itertools
import json
import pickle
import time
from pathlib import Path

import numpy as np
from scipy.stats import t as student
from threadpoolctl import threadpool_limits


INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
START = time.monotonic()
SEED = 161226
RATES = np.array([1., .99, .975, .95, .9, .85, .8, .75, .65, .5, .35, .2, .1, .05])
PATTERNS = np.array(list(itertools.product([0, 1, -1], repeat=4)))
POOL_RATES = True  # False reproduces the primary per-output run.
DRAW_SEED = 171226
REPEATS = 32
GRID = np.array([.5,1.,2.,4.,8.,16.])
STEPS = np.array([.25,.5,1.])
LABELS = ["independent"] + [str(x)+"@"+str(w) for x in [*GRID, "mixture"] for w in STEPS]
BITS = np.array(list(itertools.product([0,1],repeat=4)),dtype=bool)
FLOOR = 1e-5


def log(*args):
    message = f"{time.monotonic()-START:.1f}s " + " ".join(map(str, args))
    print(message, flush=True)
    with (OUTPUT / "run.log").open("a") as stream:
        print(message, file=stream)


def load_batch(split):
    path = next(p for p in INPUT.rglob(split) if p.is_file() and (p.parent / "meta").exists())
    with path.open("rb") as f:
        obj = pickle.load(f, encoding="latin1")
    return obj["data"].reshape(-1, 3, 32, 32), np.asarray(obj["fine_labels"])


def encoder():
    import torch
    from torchvision.models import resnet18

    path = next(INPUT.rglob("resnet18.pth"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    log("device", torch.cuda.get_device_name(), "torch", torch.__version__, "weight SHA256", digest)
    if digest != "5c106cde386e87d4033832f2996f5493238eda96ccf559d1d62760c4de0613f8":
        raise ValueError("Unexpected legacy ResNet-18 weights")
    model = resnet18(weights=None)
    # The pinned PyTorch resnet18-5c106cde checkpoint uses legacy tar storage.
    weights = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(weights)
    model.fc = torch.nn.Identity()
    return model.eval().to("cuda", memory_format=torch.channels_last)


def encode(model, raw):
    import torch
    from torch.nn.functional import interpolate

    mean = torch.tensor([.485, .456, .406], device="cuda")[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device="cuda")[None, :, None, None]
    rows = []
    with torch.inference_mode():
        for offset in range(0, len(raw), 256):
            x = torch.as_tensor(raw[offset:offset+256].copy(), device="cuda").float()/255
            x = interpolate(x, size=(160, 160), mode="bilinear", align_corners=False)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(((x-mean)/std).contiguous(memory_format=torch.channels_last))
            rows.append(out.float().cpu().numpy())
    features = np.concatenate(rows).astype(float)
    assert np.isfinite(features).all()
    return features


def choose_features(cal):
    scale = cal.std(axis=0)
    eligible = np.argsort(-scale)[:256]
    corr = np.corrcoef(cal[:, eligible].T)
    left, right = np.triu_indices(len(corr), 1)
    chosen, correlations = [], []
    for k in np.argsort(-corr[left, right]):
        i, j = eligible[left[k]], eligible[right[k]]
        if i in chosen or j in chosen:
            continue
        chosen.extend([i, j])
        correlations.append(corr[left[k], right[k]])
        if len(chosen) == 8:
            break
    chosen.extend([i for i in eligible if i not in chosen][:120])
    return np.array(chosen), np.array(correlations)


def moments(x, y):
    z = np.column_stack((x, np.ones(len(x))))
    return z.T @ z/len(z), z.T @ y/len(z), y.mean(axis=0)


def changes(G, xy, q):
    """All 81 solutions are base + U @ update with eight columns of U."""
    odds = 1/q-1
    M = G + odds*np.diag(np.r_[G.diagonal()[:-1], 0.])
    inverse = np.linalg.inv(M)
    base, U = inverse @ xy, inverse[:, :8]
    i = np.arange(0, 8, 2)
    cov = np.where(PATTERNS > 0, odds, np.where(PATTERNS < 0, -min(odds**2, 1.), 0.))
    block = np.zeros((len(PATTERNS), 8, 8))
    block[:, i, i+1] = block[:, i+1, i] = G[i, i+1]*cov
    correction = np.linalg.solve(np.eye(8)+block @ U[:8], -block @ base[:8])
    return base, U, correction


def menu(train, valid):
    G, xy, _ = train
    T, ty, yy = valid
    scores, coefs = [], []
    for q in RATES:
        b, U, step = changes(G, xy, q)
        base = (b*(T @ b - 2*ty)).sum(axis=0)+yy
        linear = 2*U.T @ (T @ b - ty)
        scores.append(base + (step*((U.T @ T @ U) @ step + linear)).sum(axis=1))
        coefs.append((b, U, step))
    return np.array(scores), coefs


def interval(data):
    delta = student.ppf(.975, len(data)-1)*np.std(data, ddof=1)/np.sqrt(len(data))
    return [float(np.mean(data)), float(np.mean(data)-delta), float(np.mean(data)+delta)]


def dot(a,b):
    return (a*b).sum(axis=1)


def cross(a,b):
    return a[:,0]*b[:,1]-a[:,1]*b[:,0]


def triangle(p,a,b):
    """Project p onto conv(0,a,b). Return distance squared and coefficients on a,b."""
    det = cross(a,b)
    denom = np.where(det == 0,1,det)
    i, j = cross(p,b)/denom, cross(a,p)/denom
    interior = (det != 0)&(i>=0)&(j>=0)&(i+j<=1)
    def segment(w,offset=0):
        length = dot(w,w)
        return np.clip(dot(p-offset,w)/np.where(length==0,1,length),0,1)
    alpha,beta,g = segment(a),segment(b),segment(b-a,a)
    best = np.where(interior,0.,np.inf)
    for s,t in ((alpha,np.zeros_like(i)),(np.zeros_like(j),beta),(1-g,g)):
        d = p-s[:,None]*a-t[:,None]*b
        cost = dot(d,d)
        take = cost<best
        best,i,j = np.minimum(best,cost),np.where(take,s,i),np.where(take,t,j)
    return best,i,j



def choose_base(x,y,k=3):
    """Training-only tuning of the common probability for each label."""
    losses = 0.
    for j in range(k):
        use = np.arange(len(x))%k != j
        G,f,_ = moments(x[use],y[use])
        T,g,h = moments(x[~use],y[~use])
        D = np.diag(np.r_[G.diagonal()[:-1],0.])
        coef = np.linalg.solve(G+(1/RATES-1)[:,None,None]*D,np.broadcast_to(f,(len(RATES),)+f.shape))
        losses += (coef*(T@coef-2*g)).sum(1)+h
    if POOL_RATES:
        return np.full(y.shape[1],losses.mean(-1).argmin())
    return losses.argmin(0)


def prepare(train, rates):
    """Eliminate the 120 nuisance features and one intercept in every joint refit."""
    G, xy, yy = train
    tasks = len(yy)
    base = np.empty_like(xy)
    U = np.empty((tasks,len(G),8))
    S = np.empty((tasks,8,8))
    for index in np.unique(rates):
        mask = rates == index
        M = G+(1/RATES[index]-1)*np.diag(np.r_[G.diagonal()[:-1],0.])
        inv = np.linalg.inv(M)
        base[:,mask] = inv @ xy[:,mask]
        S[mask] = np.linalg.inv(inv[:8,:8])
        U[mask] = inv[:,:8] @ S[mask][0]
    q = RATES[rates]
    # The first eight unpenalized coordinates have Schur complement S0.
    S0 = S-(1/q-1)[:,None,None]*np.diag(G.diagonal()[:8])
    return base,U,S0,(S@base[:8].T[...,None])[...,0],q


def projected_scores(prep, valid, coef):
    """coef = ..., outputs, 8 after full joint refit."""
    T, ty, yy = valid
    base,U = prep[:2]
    delta = coef-base[:8].T
    loss = yy+(base*(T@base-2*ty)).sum(0)
    grad = 2*(U.transpose(0,2,1)@(T@base-ty).T[...,None])[...,0]
    H = U.transpose(0,2,1)@(T@U)
    return loss+(delta*((H@delta[...,None])[...,0]+grad)).sum(-1)


def prior_candidates(z, noise):
    """z = label, pair, 2. Fit empirical weights on this training set only."""
    rot = np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
    y = (z/noise)@rot
    xs = np.r_[0.,GRID,32.,64.]
    a = np.sqrt(xs[:,None,None,None]/2)
    v = a*y
    logp = (np.logaddexp(v,-v)-np.log(2.)).sum(-1)-xs[:,None,None]/2
    like = np.exp(logp-logp.max(0))
    weights = np.ones(len(xs))/len(xs)
    for _ in range(40):
        post = weights[:,None,None]*like
        post /= post.sum(0)
        weights = (.1+post.sum(axis=(1,2)))/(.1*len(xs)+post.shape[1]*post.shape[2])
    post = weights[:,None,None]*like
    post /= post.sum(0)
    means = (a*np.tanh(v)@rot)*noise
    mix = (post[...,None]*means).sum(0)
    return np.concatenate((means[1:7],mix[None])),weights


def project(z,m,W,r):
    """All closest points and their rates. Last axis stores q1, q2, joint."""
    # Flatten observations consistently for triangle projection.
    z = np.broadcast_to(z,m.shape).reshape(-1,2)
    target = m.reshape(-1,2)
    A = np.broadcast_to(W,m.shape+(2,)).reshape(-1,2,2)
    rho = np.broadcast_to(r,m.shape[:-1]).ravel()
    u,v = A[:,0],A[:,1]
    p1,p2 = dot(z,u)[:,None]*u, dot(z,v)[:,None]*v
    d1,a,b = triangle(target,z,p1)
    d2,c,d = triangle(target,z,p2)
    d3,e,f = triangle(target,p1,p2)
    def smaller(h,k):
        den = h+(1-rho**2)*k
        return h*(h+k)/np.where(den>0,den,1.)
    def law(q1,q2,joint):
        return np.stack((q1,q2,joint),axis=1).reshape(m.shape[:-1]+(3,))
    q1,q2 = np.where(d1<=d2,a+b,smaller(c,d)),np.where(d1<=d2,smaller(a,b),c+d)
    nested = law(q1,q2,np.minimum(q1,q2))
    disjoint = law(e,f,np.zeros_like(e))
    switch = (d3+1e-18<np.minimum(d1,d2)).reshape(m.shape[:-1])
    # Independent attainability: beta_i times normal-equation residual_i >= 0.
    # If the target is outside, the closest fit lies on one of four segments.
    den = cross(u,v)
    coeff = np.stack((cross(target,v)/den,cross(u,target)/den),axis=1)
    residual = np.stack((dot(z-target,u),dot(z-target,v)),axis=1)
    exact = np.all(coeff*residual>=0,axis=1)
    q = np.divide(coeff,coeff+residual,out=np.ones_like(coeff),where=coeff+residual!=0)
    best = np.where(exact,0.,np.inf)
    for j,p in enumerate((p1,p2)):
        for edge in (0,1):
            direction = z-p if edge else p
            start = p if edge else np.zeros_like(p)
            length = dot(direction,direction)
            t = np.clip(dot(target-start,direction)/np.where(length==0,1,length),0.,1.)
            error = target-start-t[:,None]*direction
            sq = dot(error,error)
            take = sq<best
            if edge:
                q[take,j] = 1.
                q[take,1-j] = (t/(1-rho**2+t*rho**2))[take]
            else:
                q[take,j] = t[take]
                q[take,1-j] = 0.
            best = np.minimum(best,sq)
    assert np.all(best+1e-10>=np.minimum(d1,d2))
    iid = law(q[:,0],q[:,1],q[:,0]*q[:,1])
    return iid,nested,disjoint,switch


def model_laws(train,prep):
    G,xy,yy = train
    base,_,_,_,q = prep
    scale = np.sqrt(G.diagonal()[:8]).reshape(4,2)
    i = np.arange(0,8,2)
    r = G[i,i+1]/np.prod(scale,axis=1)
    W = np.array([[1,1],[1,-1]])[None]*np.sqrt(np.stack((1+r,1-r),1)[:,None,:]/2)
    beta = base[:8].T.reshape(-1,4,2)*scale
    current = (W.transpose(0,2,1)@beta[...,None])[...,0]
    resid = (xy-G@base)[:8].T.reshape(-1,4,2)/scale
    z = current + (np.linalg.inv(W)@resid[...,None])[...,0]
    train_mse = yy+(base*(G@base-2*xy)).sum(0)
    # An absent outcome has zero z.
    return z, current, W, r, train_mse


def refit(train,prep,laws):
    G = train[0]
    S0,rhs = prep[2:4]
    q = np.clip(laws[...,:2],FLOOR,1.)
    joint = np.clip(laws[...,2],np.maximum(0.,q.sum(-1)-1),q.min(-1))
    odds = (1/q-1).reshape(q.shape[:-2]+(8,))
    cov = joint/q.prod(-1)-1
    M = np.broadcast_to(S0,odds.shape+(8,)).copy()
    i = np.arange(8)
    M[...,i,i] += G.diagonal()[:8]*odds
    j = i[::2]
    M[...,j,j+1] = M[...,j+1,j] = M[...,j,j+1]+G[j,j+1]*cov
    return np.linalg.solve(M,np.broadcast_to(rhs,odds.shape)[...,None])[...,0]


def fit_family(train,prep,n,check=False):
    z,current,W,r,mse = model_laws(train,prep)
    noise = np.sqrt(np.maximum(mse,1e-12)/n)[:,None,None]
    candidates,weights = prior_candidates(z,noise)
    targets = current+(candidates[:,None]-current)*STEPS[None,:,None,None,None]
    targets = np.concatenate([current[None],targets.reshape((-1,)+z.shape)])
    iid,nest,disj,switch = project(z,targets,W,r)
    # The baseline prediction is representable by both iid and nested masks.
    # Use the original law for the unchanged baseline. Reconstructing that
    # same prediction via a different law and flooring a near-zero keep
    # can perturb coefficients. Retain the disjoint alternative for direct CV.
    q0 = np.broadcast_to(prep[-1][:,None],z.shape[:-1])
    nest[0] = np.stack((q0,q0,q0**2),axis=-1)
    switch[0]=False
    tri = np.where(switch[...,None],disj,nest)
    laws = np.stack((iid,nest,tri))
    laws[0,0,...,0] = laws[0,0,...,1] = prep[-1][:,None]
    # For independent q at a boundary, enforce exact independence after flooring.
    laws[0,...,2] = np.clip(laws[0,...,:2],FLOOR,1).prod(-1)
    coefs = refit(train,prep,laws)
    np.testing.assert_allclose(coefs[:,0],np.broadcast_to(prep[0][:8].T,coefs[:,0].shape),atol=1e-10)
    if check:
        for f in range(3):
            for model in [3,12,21]:
                verify_solution(train,prep,laws[f,model],coefs[f,model],model)
    return coefs,nest,disj,switch,weights


def verify_solution(train,prep,laws,coefs,j):
    G,xy,_ = train
    M = G+(1/prep[-1][j]-1)*np.diag(np.r_[G.diagonal()[:-1],0.])
    for i,(a,b,h) in enumerate(laws[j]):
        a,b = np.clip([a,b],FLOOR,1.)
        h = np.clip(h,max(0,a+b-1),min(a,b))
        k = 2*i
        M[k,k],M[k+1,k+1] = G[k,k]/a,G[k+1,k+1]/b
        M[k,k+1] = M[k+1,k] = G[k,k+1]*h/(a*b)
    expected = np.linalg.solve(M,xy[:,j])
    got = prep[0][:,j]+prep[1][j]@(coefs[j]-prep[0][:8,j])
    np.testing.assert_allclose(got,expected,atol=1e-9)


def all_patterns(train,prep,nest,disj):
    laws = np.where(BITS[:,None,:,None],disj,nest)
    return refit(train,prep,laws)

METHODS = ["independent","pooled_independent","direct81","direct_joint",
           "individual","nested","triangle","matched_individual","matched_nested",
           "direct16","direct_target","oracle16","oracle_targets","oracle_all"]
PAIRED = ["independent","pooled_independent","direct81","direct_joint",
          "individual","nested","matched_individual","matched_nested","direct16",
          "direct_target","oracle16","oracle_targets","oracle_all"]


def train_draw(x,y,check=False):
    outer = []
    scores,cal = 0.,0.
    for j in range(4):
        valid = np.arange(len(x))%4==j
        a,b = x[~valid],y[~valid]
        train,held = moments(a,b),moments(x[valid],y[valid])
        scores += menu(train,held)[0]/4
        inner_rates = choose_base(a,b)
        prep = prepare(train,inner_rates)
        coefs,nested,disjoint,_,_ = fit_family(train,prep,len(a))
        cal += projected_scores(prep,held,coefs)/4
        outer.append((train,prep,held,nested,disjoint))
    ids = np.arange(y.shape[1])
    rates = scores[:,0].argmin(0)
    pooled = scores[:,0].mean(-1).argmin()
    if POOL_RATES:
        rates[:] = pooled
    direct81 = scores[rates,:,ids].argmin(1)
    joint = np.unravel_index(scores.reshape(-1,len(ids)).argmin(0),scores.shape[:2])
    best = cal.mean(-1).argmin(-1)
    k = best[2]
    direct_target = cal[2].argmin(0)
    cv16 = 0.
    for train,prep,held,nest,disj in outer:
        cand = all_patterns(train,prep,nest[k],disj[k])
        cv16 += projected_scores(prep,held,cand)/4
    direct16 = cv16.argmin(0)
    train = moments(x,y)
    prep = prepare(train,rates)
    params,nest,disj,switch,weights = fit_family(train,prep,len(x),check)
    pat = all_patterns(train,prep,nest[k],disj[k])
    bits = switch[k].astype(int)@np.array([8,4,2,1])
    np.testing.assert_allclose(pat[bits,ids],params[2,k],atol=1e-9)
    return dict(train=train,rates=rates,pooled=pooled,old_pattern=direct81,joint=joint,
                best=best,params=params,pat=pat,bits=bits,direct16=direct16,
                forced=1+int(cal[2,1:].mean(-1).argmin()),
                direct_target=direct_target,weights=weights,
                switched=float(switch[k].mean()),chosen_cal=cal.mean(-1).tolist())


def evaluate(draw,held):
    t = draw["train"]
    rate = draw["rates"]
    ids = np.arange(len(rate))
    prep = prepare(t,rate)
    scores = menu(t,held)[0]
    losses = projected_scores(prep,held,draw["params"])
    pat = projected_scores(prep,held,draw["pat"])
    a,b,k = draw["best"]
    p = draw["pooled"]
    indep = scores[rate,0,ids]
    np.testing.assert_allclose(indep,losses[0,0],atol=1e-10)
    np.testing.assert_allclose(pat[draw["bits"],ids],losses[2,k],atol=1e-10)
    vals = np.array([indep,scores[p,0],scores[rate,draw["old_pattern"],ids],
                     scores[draw["joint"][0],draw["joint"][1],ids],
                     losses[0,a],losses[1,b],losses[2,k],losses[0,k],losses[1,k],
                     pat[draw["direct16"],ids],losses[2,draw["direct_target"],ids],
                     pat.min(0),losses.min((0,1)),np.minimum(pat.min(0),losses.min((0,1)))])
    assert len(vals)==len(METHODS)
    np.testing.assert_array_less(vals[-1]-1e-12,vals[6])
    forced = draw["forced"]
    return dict(mse=vals.mean(-1).tolist(),model=draw["best"].tolist(),
                forced_model=forced,forced_mse=losses[:,forced].mean(-1).tolist(),
                switch=draw["switched"],rate=float(RATES[rate].mean()),pooled=float(RATES[p]),
                weights=draw["weights"].tolist(),oracle16_disjoint=float(BITS[pat.argmin(0)].mean()),
                changed_tasks=float((draw["bits"]!=0).mean()),
                per_target_mse=losses.mean(-1).tolist())


def summarize(rows):
    arr = np.array([row["mse"] for row in rows])
    comp = {name:interval(arr[:,METHODS.index(name)]-arr[:,6]) for name in PAIRED}
    return dict(mean_mse=dict(zip(METHODS,arr.mean(0).tolist())),
                minus_triangle=comp,decision={k:interval([row[k] for row in rows]) for k in
                                             ["switch","changed_tasks","oracle16_disjoint","rate","pooled"]},
                model_counts=[np.bincount([row["model"][k] for row in rows],
                                           minlength=len(LABELS)).tolist() for k in range(3)],
                draws=rows)


def main():
    model = encoder()
    raw,labels = load_batch("train")
    features = encode(model,raw)
    assert len(features)==50000 and np.unique(labels).size==100
    order = np.random.default_rng(SEED).permutation(len(raw))
    cal,pool = order[:5000],order[5000:]
    cols,corr = choose_features(features[cal])
    assert cols[:8].tolist()==[193,56,387,340,481,435,280,255]
    mean,sd = features[cal][:,cols].mean(0),features[cal][:,cols].std(0)
    x = (features[:,cols]-mean)/sd
    log("pooled rate tuning",POOL_RATES)
    log("channels",cols[:8],"correlations",corr,"repeat seed",DRAW_SEED)
    decisions = {}
    for n in (2000,500,8000):
        rng = np.random.default_rng(DRAW_SEED+n)
        decisions[n]=[]
        for i in range(REPEATS):
            ids = rng.choice(pool,n,replace=False)
            decisions[n].append(train_draw(x[ids],np.eye(100)[labels[ids]],check=(i==0)))
            if (i+1)%8==0:
                log("training draws complete",n,i+1)
    log("all training choices and candidate coefficients frozen, starting evaluation")
    images,test_label = load_batch("test")
    tx = (encode(model,images)[:,cols]-mean)/sd
    ty = np.eye(100)[test_label]
    assert len(tx)==10000
    held = moments(tx,ty)
    result = dict(pooled_rates=POOL_RATES,seed=DRAW_SEED,repeats=REPEATS,columns=cols.tolist(),correlations=corr.tolist(),
                  labels=LABELS,rates=RATES.tolist(),methods=METHODS,cells={})
    for n,draws in decisions.items():
        first = draws[0]
        base,U,*_ = prepare(first["train"],first["rates"])
        coef = first["params"][2,first["best"][2]]
        fit = base+np.einsum("toi,ti->ot",U,coef-base[:8].T)
        explicit = np.column_stack([tx,np.ones(len(tx))])@fit
        rows = [evaluate(draw,held) for draw in draws]
        np.testing.assert_allclose(((explicit-ty)**2).mean(),rows[0]["mse"][6],atol=1e-10)
        result["cells"][n] = summarize(rows)
        log("budget",n,"means",result["cells"][n]["mean_mse"])
        log("comparison",n,result["cells"][n]["minus_triangle"])
    (OUTPUT/"metrics.json").write_text(json.dumps(result,allow_nan=False))
    log("complete")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
