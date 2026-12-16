"""Exact finite-step SGD risk on MNIST for four frozen activations and ten outputs.

Run: OPENBLAS_NUM_THREADS=1 python dropout/quartet_pilot.py
Scores are mean sum of ten squared errors, evaluated on the ordinary dense head.
"""
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
HORIZONS = (20, 100, 300)
RATES = (.001, .002, .004, .008, .016, .032, .064, .128)
FOLDS = 8
HEAD_PER_CLASS = 48
GROUPS = 24
BITS = np.array(list(itertools.product((0., 1.), repeat=4)))
LAWS = ("iid50", "even50", "odd50", "iid80", "dense")
SELECTION = LAWS[:3]
EPS = 1e-12


def mask_moments(law):
    q = {"iid80": .8, "dense": 1.}.get(law, .5)
    count = BITS.sum(1)
    weights = q**count * (1-q)**(4-count)
    if law == "even50":
        weights *= 2*(count % 2 == 0)
    if law == "odd50":
        weights *= 2*(count % 2 == 1)
    masks = BITS/q
    return [np.einsum("m," + ",".join("m"+letter for letter in letters) + "->"+letters,
                      weights, *([masks]*len(letters))) for letters in ("i","ij","ijk","ijkl")]


MOMENTS = {law:mask_moments(law) for law in LAWS}


def sufficient(x, y):
    sign = np.arange(10)
    labels = (y[:,None] == sign) - .1
    return (x.T@x / len(x), x.T@labels / len(x), np.mean(np.sum(labels**2,axis=1)))


def fit_moments(x,y):
    # Pairing feature outer products allows computing all required tensors by dense multiplication.
    y = (y[:,None] == np.arange(10)) - .1
    n = len(x)
    x2 = (x[:,:,None]*x[:,None,:]).reshape(n,16)
    x3 = (x2[:,:,None]*x[:,None,:]).reshape(n,64)
    return (x.T@x/n, x.T@y/n,
            (x2.T@x2/n).reshape(4,4,4,4),
            (x3.T@y/n).reshape(4,4,4,10),
            (x2.T@np.sum(y*y,axis=1)/n).reshape(4,4))


def operators(base,law,eta):
    G,B,F,H,J = base
    m1,m2,m3,m4 = MOMENTS[law]
    G = G*m2
    B = B*m1[:,None]
    F = F*m4
    H = H*m3[:,:,:,None]
    J = J*m2
    # E[W Wᵀ] is the sum of the second moments over the ten class heads.
    I = np.eye(4)
    A = I - eta*G
    S = np.eye(16)-eta*(np.kron(I,G)+np.kron(G,I))+eta**2*F.reshape(16,16)
    # Cross term in update of E[W Wᵀ] depends linearly on the previous mean W.
    cross = eta*np.einsum("ik,jc->ijkc",I,B)-eta**2*H
    return A,eta*B,S,(cross+cross.swapaxes(0,1)).reshape(16,40),eta**2*J.ravel()


def trajectory(base,law,eta,horizons):
    A,b,S,U,v = operators(base,law,eta)
    w = np.zeros((4,10))
    p = np.zeros(16)
    ans = {}
    with np.errstate(over="ignore",invalid="ignore"):
        for t in range(1, max(horizons)+1):
            p = S@p + U@w.ravel() + v
            w = A@w+b
            if t in horizons:
                ans[t] = (w.copy(),p.reshape(4,4).copy())
    return ans


def risk(statistic,moments):
    C,B,y2 = statistic
    w,p = moments
    return y2 - 2*np.sum(B*w) + np.sum(C*p)


def check():
    # Independent direct summation of the first two updates over examples and masks.
    rng = np.random.default_rng(853)
    x = rng.normal(size=(3,4)); y = np.array([6,1,8]); base=fit_moments(x,y)
    yy = (y[:,None] == np.arange(10)) - .1
    for law,keep in [("even50",0),("odd50",1),("iid50",None)]:
        m = 2*BITS if keep is None else 2*BITS[np.sum(BITS,axis=1)%2 == keep]
        z=(x[:,None,:]*m).reshape(-1,4)
        tgt=np.repeat(yy,len(m),axis=0)
        eta=.02
        ws=[]; ps=[]
        for u,lab in zip(z,tgt):
            w1=eta*u[:,None]*lab[None,:]
            w2=w1[None,:,:]-eta*z[:,:,None]*(z@w1-tgt)[:,None,:]
            ws.append(w2.mean(0)); ps.append(np.einsum("mic,mjc->ij",w2,w2)/len(z))
        got=trajectory(base,law,eta,(2,))[2]
        np.testing.assert_allclose(got[0],np.mean(ws,axis=0),rtol=1e-11,atol=1e-14)
        np.testing.assert_allclose(got[1],np.mean(ps,axis=0),rtol=1e-11,atol=1e-14)
    for law in SELECTION[1:]:
        for orig,alt in zip(MOMENTS["iid50"][:3],MOMENTS[law][:3]):
            np.testing.assert_allclose(orig,alt)


def choose_quartets(x):
    rng = np.random.default_rng(93381)
    quartets=np.asarray(list(itertools.combinations(range(x.shape[1]),4)))
    active=x>0
    g=x.T@x/len(x)
    corr=g/np.sqrt(g.diagonal()[:,None]*g.diagonal()[None,:]).clip(1e-15)
    rms=x.std(axis=0)
    viable=(rms>.001)&(active.mean(0)>.025)&(rms>0)
    quartets=quartets[np.all(viable[quartets],axis=1)]
    co=[]; amp=[]; pair=[]
    for start in range(0,len(quartets),64):
        qs=quartets[start:start+64]
        product=x[:,qs[:,0]]*x[:,qs[:,1]]*x[:,qs[:,2]]*x[:,qs[:,3]]
        co.extend(np.mean(product>0,axis=0))
        amp.extend(np.mean(product,axis=0))
        pair.extend(sum(corr[qs[:,i],qs[:,j]] for i,j in itertools.combinations(range(4),2))/6)
    co,amp,pair=map(np.asarray,(co,amp,pair))
    ids=np.arange(len(quartets)); result={}
    def draw(pool,count):
        pool=np.asarray([j for j in pool if j not in result])
        return list(rng.choice(pool,size=count,replace=False))
    for j in draw(ids,GROUPS):
        result[j]="random"
    hi=draw(ids[co>=np.quantile(co,.9)],GROUPS)
    for j in hi: result[j]="high_coactivation"
    matched_to={}
    for j in hi:
        # Candidate availability is recorded. These are exploratory controls, not exact stratification.
        candidates=ids[(co<co[j]) & (np.abs(pair-pair[j])<=.015)]
        candidates=np.asarray([k for k in candidates if k not in result],dtype=int)
        if not len(candidates): candidates=np.asarray([k for k in ids if k not in result])
        # Sample a lower joint-activity control from the bottom quartile within this pairwise band.
        pool=candidates[co[candidates]<=np.quantile(co[candidates],.25)]
        k=pool[np.argmin(np.abs(pair[pool]-pair[j]))]
        result[k]="pair_matched"; matched_to[k]=j
    return [dict(quartet_id=int(j), group=group,units=",".join(map(str,quartets[j])),
                 cal_coactive=float(co[j]),cal_product=float(amp[j]),cal_pair_cosine=float(pair[j]),
                 matched_to=int(matched_to.get(j,-1))) for j,group in result.items()]


def folds(y,pool):
    rng=np.random.default_rng(111426)
    chunks=[rng.permutation(pool[y[pool]==c]) for c in range(10)]
    return [np.concatenate([z[k*HEAD_PER_CLASS:(k+1)*HEAD_PER_CLASS] for z in chunks])
            for k in range(FOLDS+1)]


def save_rows(name,rows):
    with (OUT/name).open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader(); out.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    check()
    filepath=HERE/"data/mnist_features.npz"
    with np.load(filepath) as f:
        X=f["train_h"].astype(float); Y=f["train_y"].astype(int)
        pool=f["head_pool_idx"]; cal=f["cal_idx"]; val=f["val_idx"]
    sets=folds(Y,pool); groups=choose_quartets(X[cal])
    save_rows("quartet_groups.csv",groups)
    tuning={}; tune_rows=[]; rows=[]; stored=[]
    for g in groups:
        idx=list(map(int,g["units"].split(",")))
        x=X[:,idx]; calC=x[cal].T@x[cal]/len(cal); vstat=sufficient(x[val],Y[val])
        tuner=sets[0]; tune_base=fit_moments(x[tuner],Y[tuner])
        qid=g["quartet_id"]
        for law in ("iid50","iid80","dense"):
            costs={t:[] for t in HORIZONS}
            for eta in RATES:
                traj=trajectory(tune_base,law,eta,HORIZONS)
                for t in HORIZONS:
                    with np.errstate(over="ignore",invalid="ignore"):
                        cost=risk(vstat,traj[t]); costs[t].append(cost if np.isfinite(cost) else np.inf)
            for t in HORIZONS:
                choice=int(np.argmin(costs[t])); tuning[qid,law,t]=RATES[choice]
                tune_rows.append(dict(quartet_id=qid,law=law,T=t,eta=RATES[choice],val_mse=costs[t][choice]))
        for fold,data in enumerate(sets[1:]):
            base=fit_moments(x[data],Y[data]); allmom={}
            for law in LAWS:
                tunedlaw="iid50" if law in SELECTION else law
                steps={t:tuning[qid,tunedlaw,t] for t in HORIZONS}
                for rate in set(steps.values()):
                    horizons=tuple(t for t,rr in steps.items() if rr==rate)
                    for t,mom in trajectory(base,law,rate,horizons).items(): allmom[law,t]=mom
            for t in HORIZONS:
                # For all three candidates weights have the same mean, so contrasts need no calibration labels.
                baseline=allmom["iid50",t]
                scores={law:float(np.sum(calC*(allmom[law,t][1]-baseline[1]))) for law in SELECTION}
                for law in SELECTION:
                    np.testing.assert_allclose(allmom[law,t][0],baseline[0],atol=1e-11)
                best=min(SELECTION,key=lambda law:scores[law])
                commoneta=tuning[qid,"iid50",t]
                rows.append(dict(quartet_id=qid,group=g["group"],fold=fold,T=t,
                                 iid50_eta=commoneta,iid80_eta=tuning[qid,"iid80",t],
                                 dense_eta=tuning[qid,"dense",t],selected=best,
                                 cal_even_minus_iid=scores["even50"],cal_odd_minus_iid=scores["odd50"],
                                 cal_even_minus_odd=scores["even50"]-scores["odd50"]))
                stored.append([allmom[law,t] for law in LAWS])
    save_rows("quartet_tuning.csv",tune_rows)
    save_rows("quartet_predictions.csv",rows)
    # Test features and labels are first loaded after recording every selection and its predicted size.
    lock=digest(OUT/"quartet_predictions.csv")
    with np.load(filepath) as f:
        Xtest=f["test_h"].astype(float); Ytest=f["test_y"].astype(int)
    teststats={g["quartet_id"]:sufficient(Xtest[:,list(map(int,g["units"].split(",")))],Ytest)
               for g in groups}
    for row,allmom in zip(rows,stored):
        stats=teststats[row["quartet_id"]]
        risks={k:risk(stats,v) for k,v in zip(LAWS,allmom)}
        for law in LAWS: row["test_"+law]=float(risks[law])
        row["test_even_minus_odd"]=float(risks["even50"]-risks["odd50"])
        row["test_iid_minus_selected"]=float(risks["iid50"]-risks[row["selected"]])
        row["test_iid_minus_oracle"]=float(risks["iid50"]-min(risks[k] for k in SELECTION))
    save_rows("quartet_test.csv",rows)
    summary=dict(artifact_sha256=digest(filepath),predictions_sha256=lock,total_quartets=len(groups),
                 selection_classes=GROUPS,head_replicates=FOLDS,head_size=HEAD_PER_CLASS*10,
                 val_n=len(val),cal_n=len(cal),test_n=len(Ytest),step_grid=RATES,
                 primary_horizon=100,loss="mean sum of squared one-hot errors; fixed 0.1 intercept",
                 grouping_seed=93381,head_split_seed=111426,enumeration_check_pass=True,metrics=[])
    for t in HORIZONS:
        for group in ("all","high_coactivation","random","pair_matched"):
            subset=[row for row in rows if row["T"]==t and (group=="all" or row["group"]==group)]
            def arr(k): return np.array([r[k] for r in subset])
            predicted=arr("cal_even_minus_odd"); actual=arr("test_even_minus_odd")
            entry=dict(T=t,group=group,n_cases=len(subset),pearson=np.corrcoef(predicted,actual)[0,1],
                       spearman=spearmanr(predicted,actual).statistic,
                       sign_accuracy=float(np.mean(np.sign(predicted)==np.sign(actual))),
                       mae=float(np.mean(np.abs(predicted-actual))),
                       median_abs_effect=float(np.median(np.abs(actual))),
                       mean_abs_effect=float(np.mean(np.abs(actual))),
                       folds_mean_gain=[float(np.mean([r["test_iid_minus_selected"] for r in subset if r["fold"]==k])) for k in range(FOLDS)])
            for thresh in (1e-12,1e-7,1e-5):
                use=np.abs(actual)>thresh
                entry["non_ties_"+str(thresh)]=int(np.sum(use))
                entry["sign_accuracy_"+str(thresh)]=float(np.mean(np.sign(predicted[use])==np.sign(actual[use]))) if np.any(use) else None
            for key in ["test_"+law for law in LAWS]+["test_iid_minus_selected","test_iid_minus_oracle"]:
                entry[key]=float(np.mean(arr(key)))
            summary["metrics"].append(entry)
    (OUT/"quartet_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps([m for m in summary["metrics"] if m["T"]==100],indent=2),flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
