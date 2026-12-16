"""Paired finite-horizon MNIST linear-readout pilot. Run with anaconda Python and numpy/scipy."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
LAW = {
    "iid50": (0.5, "iid"),
    "odd": (0.5, "odd"),
    "even": (0.5, "even"),
    "rollout": (0.5, "rollout"),
    "random_rollout": (0.5, "rollout"),
    "iid75": (0.75, "iid"),
    "iid90": (0.90, "iid"),
    "no_dropout": (1., "dense"),
    "mask_mean": (0.5, "averaged"),
}
GRID = [.0015, .003, .006, .012, .024, .048]
BATCH = 8
STEPS = 300
REPS = 24
SETS = 14
PRETRAIN_CLIP = 6.
PAIRS = list(itertools.combinations(range(4), 2))
TOL = 1e-14


def design(h):
    """Append an unmasked intercept. Bound rare RMS-normalized ReLU activations."""
    return np.column_stack((np.minimum(h, PRETRAIN_CLIP), np.ones(len(h)))).astype(float)


def make_groups(h):
    """Partition using average pairwise cosine of *centered* activations, labels unused."""
    h = h[:, :-1].copy()
    h -= h.mean(0)
    h /= np.maximum(np.linalg.norm(h, axis=0), 1e-9)
    corr = h.T @ h
    remain = list(range(h.shape[1]))
    groups = []
    while remain:
        candidates = itertools.combinations(remain, 4)
        group = max(candidates, key=lambda g: sum(corr[g[i], g[j]] for i, j in PAIRS))
        groups.append(group)
        remain = [i for i in remain if i not in group]
    return np.asarray(groups)


def continuation_matrices(h, eta, terminals):
    """Backward recursion for quadratic continuation values under independent p=1/2 masks.

    For a random minibatch Hessian H_B the exact operator is E[(I-eta H_B)P(I-eta H_B)].
    T[a,b,c,d] stores E[z_a z_b z_c z_d] for independent inverted dropout coordinates z,
    including an unmasked intercept. Repeated stochastic examples and masks are iid per step.
    """
    n, d = h.shape
    h2 = (h[:, :, None] * h[:, None, :]).reshape(n, d*d)
    four = h2.T @ h2 / n
    a, b, c, e = np.ogrid[:d,:d,:d,:d]
    repeats = ((b != d-1) & (b == a)).astype(int)
    repeats = repeats + ((c != d-1) & ((c == a) | (c == b)))
    repeats = repeats + ((e != d-1) & ((e == a) | (e == b) | (e == c)))
    four *= np.exp2(repeats).reshape(d*d, d*d)
    M = h.T @ h / n
    i = np.arange(d-1)
    M[i, i] *= 2
    I = np.eye(d)
    drift = I-eta*M
    P = np.stack(terminals).copy()
    before = np.empty((STEPS, len(P), d,d))
    for t in reversed(range(STEPS)):
        before[t] = P
        fourth_update = (P.reshape(len(P), -1) @ four.T).reshape(P.shape)
        P = drift @ P @ drift + (eta**2/BATCH)*(fourth_update - M @ P @ M)
    return before


def coefficients(P, groups):
    """At q=.5, half the even-minus-odd difference in fourth-moment contribution.

    For a single example this coefficient is 4 eta² times the product of activations
    times sum_{i<j}<w_i,w_j> P_{complement pair}. For B iid masks sum over B then /B².
    """
    return np.stack([P[...,groups[:,k],groups[:,l]]
                     for i,j in PAIRS for k,l in [sorted(set(range(4))-{i,j})]], axis=-1)


def run_trajectory(h, y, indices, uniforms, law, eta, groups, p_seq=None, test_replay_seq=None):
    q, mode = LAW[law]
    R, T, B = indices.shape
    d = h.shape[1]
    W = np.zeros((R,d,10))
    odd_fraction = np.zeros(R)
    divergence = np.zeros(R, dtype=bool)
    exact_adv = np.zeros(R)
    if mode != 'iid' and mode not in ('dense','averaged'):
        ordered = groups.ravel()
        locations = groups[:,-1]
    gradient_scale = eta / B
    for t in range(T):
        H = h[indices[:,t]]
        Y = y[indices[:,t]]
        if mode == "averaged" or mode == "dense":
            G = H.transpose(0,2,1) @ (H @ W - Y)
            if mode == "averaged":
                HW = (H[:,:,:-1]**2).sum(axis=1)[:,:,None] * W[:,:-1]
                G[:,:-1] += HW
        else:
            M = uniforms[:,t] < q
            if mode in ('rollout','odd','even'):
                quartet_bits = M[:,:,ordered].reshape(R,B,-1,4)
                if mode == "rollout":
                    readout = W[:,groups,:]
                    weights = np.stack([np.einsum('rgi,rgi->rg',readout[:,:,i],readout[:,:,j])
                                        for i,j in PAIRS],axis=-1)
                    score = (weights * p_seq[t]).sum(axis=-1)
                    choose_odd = score >= 0
                    if test_replay_seq is not None:
                        test_score = (weights * test_replay_seq[t]).sum(axis=-1)
                        H_groups = H[:,:,ordered].reshape(R,B,-1,4)
                        coact = np.prod(H_groups,axis=-1).sum(axis=1)
                        exact_adv += (4 * eta**2 / B**2) * (
                            np.where(choose_odd, test_score, -test_score) * coact).sum(axis=-1)
                else:
                    choose_odd = np.full((R,len(groups)), mode == "odd")
                odd_fraction += choose_odd.mean(1)/T
                parity3 = np.logical_xor.reduce(quartet_bits[:,:,:,:3],axis=-1)
                M[:,:,locations] = np.logical_xor(parity3,choose_odd[:,None,:])
            Z = H.copy()
            Z[:,:,:-1] *= M/q
            G = Z.transpose(0,2,1) @ (Z @ W - Y)
        W -= gradient_scale*G
        dead = (~np.isfinite(W).all(axis=(1,2))) | (np.abs(W).max(axis=(1,2))>1e8)
        divergence |= dead
        if dead.any():
            W[dead] = 0
    return W, odd_fraction, exact_adv, divergence


def summary_moments(h, y):
    return h.T @ h / len(h), h.T @ y / len(h)


def mse(W, moments):
    C,D = moments
    return (np.sum(W*(C@W),axis=(1,2))-2*np.sum(W*D,axis=(1,2))+1.0)


def accuracy(W,h,y):
    out=[]
    for w in W:
        out.append(np.mean(np.argmax(h @ w,axis=1)==y))
    return np.array(out)


def draws(n, d, reps, seed):
    rg = np.random.default_rng(seed)
    return (rg.integers(n, size=(reps,STEPS,BATCH)),
            rg.random((reps,STEPS,BATCH,d-1),dtype=np.float32))


def dump(path, rows):
    with (OUT/path).open("w",newline="") as fp:
        writer=csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def head_ids(y, pool, n, seed):
    """Draw a class-balanced head sample without replacement from a disjoint train pool."""
    rg=np.random.default_rng(seed)
    return np.concatenate([rg.choice(pool[y[pool]==k],n//10+int(k<n%10),replace=False)
                           for k in range(10)])


def tune(train, y, yhot, pool, val_mom, groups, n):
    rng_rows=[]
    vals={law:np.zeros(len(GRID)) for law in ("iid50","iid75","iid90","no_dropout","mask_mean","odd","even")}
    for k in range(4):
        ids=head_ids(y,pool,n,13001+k)
        H=train[ids]; Y=yhot[ids]
        index,u=draws(n,H.shape[1],6,16101+k)
        for law in vals:
            for a,eta in enumerate(GRID):
                W,_,_,div=run_trajectory(H,Y,index,u,law,eta,groups)
                score=mse(W,val_mom)
                score[div]=1e16
                vals[law][a] += score.mean()/4
                rng_rows.append(dict(n=n,tuning_set=k,method=law,eta=eta,
                                     validation_mse=score.mean(),diverged=int(div.sum())))
    return {law:GRID[np.argmin(s)] for law,s in vals.items()},rng_rows


def paired_summary(rows):
    comparisons=[]
    for n in (256,1024):
        data=[r for r in rows if r['n']==n]
        for cand in [r['method'] for r in data if r['head_set']==0 and r['seed']==0]:
            for metric in ('test_mse','test_accuracy','train_mse','signed_mse_gap'):
                scores=lambda law: np.array([r[metric] for r in data if r['method']==law]).reshape(SETS,REPS)
                delta=scores(cand)-scores('iid50')
                avg=delta.mean(1)
                # Across-head-set interval uses paired runs within each block.
                err=student_t.ppf(.975,SETS-1)*avg.std(ddof=1)/np.sqrt(SETS)
                comparisons.append(dict(n=n,method=cand,baseline='iid50',metric=metric,
                                        difference=avg.mean(),low=avg.mean()-err,high=avg.mean()+err,
                                        head_sets=SETS,mask_seeds=REPS))
    return comparisons


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=ROOT/'data/mnist_features.npz')
    parser.add_argument('--stage',choices=['all','tune','evaluate'],default='all')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    archive=np.load(args.data)
    h=design(archive['train_h'])
    y=archive['train_y']; onehot=np.eye(10)[y]
    pool=archive['head_pool_idx']; val=archive['val_idx']; cal=archive['cal_idx']
    hc=h[cal]
    C=hc.T@hc/len(cal)
    groups=make_groups(hc)
    random_groups=np.random.default_rng(29013).permutation(32).reshape(-1,4)
    config_path=OUT/'full_head_config.json'
    if args.stage in ('all','tune'):
        configs=dict(horizons=[STEPS],batch=BATCH,loss='clean sum of squared class residuals per image',
                     feature_clip=PRETRAIN_CLIP,groups=groups.tolist(),random_groups=random_groups.tolist(),
                     tuning_steps=GRID,pretrained_units=32,unmasked_bias=True,covariance_calibration_n=len(cal),
                     head_sizes=[256,1024],tuning_head_sets=list(range(13001,13005)),
                     head_seed_base=7101,head_sets=SETS,optimizer_seeds_per_head=REPS,
                     covariance_criterion='continuation value P under iid q=.5, exact finite-design and independent example/step masks',
                     reference='independent probability-.5 masks; SGD on half sum squared one-hot class residuals',
                     heldout_test='official 10000; labels used for final reported errors only')
        v_m=summary_moments(h[val],onehot[val])
        settings={}
        tunerecord=[]
        for n in (256,1024):
            settings[n], records=tune(h,y,onehot,pool,v_m,groups,n)
            tunerecord.extend(records)
            print('tuned',n,settings[n],flush=True)
        configs['validated_eta']=settings
        config_path.write_text(json.dumps(configs,indent=2)+'\n')
        dump('full_head_validation.csv',tunerecord)
        if args.stage=='tune':return
    # Load evaluation split only after model configuration has been saved.
    config=json.loads(config_path.read_text())
    test=design(archive['test_h'])
    yt=archive['test_y']
    testmom=summary_moments(test,np.eye(10)[yt])
    obs=[]
    for n in (256,1024):
        rates=config['validated_eta'][str(n)]
        eta=rates['iid50']
        arms=[(a,eta,groups) for a in ('iid50','odd','even','rollout')]
        arms.append(('random_rollout',eta,random_groups))
        arms.extend((a,rates[a],groups) for a in ('no_dropout','mask_mean','iid75','iid90'))
        arms.extend((a+'_tuned',rates[a],groups) for a in ('odd','even') if rates[a]!=eta)
        for k in range(SETS):
            ids=head_ids(y,pool,n,7101+k); H=h[ids]; Y=onehot[ids]
            trainmom=summary_moments(H,Y)
            P=continuation_matrices(H,eta,[C,testmom[0]])
            indep,u=draws(n,H.shape[1],REPS,105001+k)
            for name,rate,G in arms:
                law=name.removesuffix('_tuned')
                policy=law.endswith('rollout')
                local_coeff=coefficients(P,G) if policy else None
                W,odd,adv,div=run_trajectory(H,Y,indep,u,law,rate,G,
                    local_coeff[:,0] if policy else None,local_coeff[:,1] if policy else None)
                if np.any(div):
                    raise RuntimeError(f'Evaluation divergence in {n}, {k}, {name}')
                te=mse(W,testmom); tr=mse(W,trainmom); acc=accuracy(W,test,yt)
                for j in range(REPS):
                    obs.append(dict(n=n,head_set=k,seed=j,method=name,eta=rate,steps=STEPS,
                           train_mse=tr[j],test_mse=te[j],signed_mse_gap=te[j]-tr[j],
                           test_accuracy=acc[j],odd_fraction=odd[j] if policy else '',
                           iid_minus_policy_mse_by_continuation=adv[j] if policy else ''))
            if k in (0,SETS-1):print('evaluated',n,k+1,'of',SETS,flush=True)
    dump('full_head_runs.csv',obs)
    c=paired_summary(obs)
    dump('full_head_contrasts.csv',c)
    summaries=[]
    for n in (256,1024):
        methods=list(dict.fromkeys(r['method'] for r in obs if r['n']==n))
        for name in methods:
            x=[r for r in obs if r['n']==n and r['method']==name]
            entry=dict(n=n,method=name,steps=STEPS,eta=x[0]['eta'])
            for key in ('test_mse','test_accuracy','train_mse','signed_mse_gap','odd_fraction',
                        'iid_minus_policy_mse_by_continuation'):
                entry[key]=np.mean([r[key] for r in x]) if x[0][key]!='' else ''
            if entry['iid_minus_policy_mse_by_continuation']!='':
                gains=np.array([r['iid_minus_policy_mse_by_continuation'] for r in x]).reshape(SETS,REPS).mean(1)
                hw=student_t.ppf(.975,SETS-1)*gains.std(ddof=1)/np.sqrt(SETS)
                entry['continuation_gain_low']=gains.mean()-hw
                entry['continuation_gain_high']=gains.mean()+hw
            else:
                entry['continuation_gain_low']='';entry['continuation_gain_high']=''
            summaries.append(entry)
    dump('full_head_summary.csv',summaries)
    for s in summaries:
        print(s['n'],s['method'],round(s['test_mse'],6),round(s['test_accuracy'],6),s['iid_minus_policy_mse_by_continuation'])

if __name__=='__main__':
    main()
