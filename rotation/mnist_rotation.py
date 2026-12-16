"""Rotate a fixed-variance synthetic target on pairs of new MNIST neural activations.

The test-feature file is opened only after saving predictions and matching choices.
Masks are averaged analytically during fitting; empirical risks use independently
drawn head sets and Gaussian training-label noise. No MNIST digit labels enter the
regression head. Empirical risk is clean squared prediction error against the teacher.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from mnist_encoder import DEFAULT_RAW, EPOCHS, HERE, SEED, forward_features, network, read_idx

NREPS = 2048
SIZES = (40, 128)
NOISE_VARIANCE = 8.
PRIMARY_Q = 0.5
U = np.linspace(0, 1, 21)
TRAJECTORY = np.stack((np.sqrt(1-U), np.sqrt(U), np.ones_like(U)))
Q_GRID = (0.35, 0.5, 0.65, 0.8, 0.9, 0.975, 1.)
K_GRID = np.linspace(-1, 1, 11)


def rows_to_csv(file, rows):
    with file.open('w', newline='') as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def groups(x):
    firing = np.mean(x > 0, axis=0)
    ids = np.where((firing > .15) & (firing < .99) & (x.std(0) > 1e-6))[0]
    corr = np.corrcoef(x[:, ids].T)
    i, j = np.triu_indices(len(ids), 1)
    result, used = [], set()
    for k in np.argsort(-corr[i, j]):
        a, b = int(ids[i[k]]), int(ids[j[k]])
        if a not in used and b not in used:
            result.append((a, b))
            used.update((a, b))
        if len(result) == 2:
            break
    return result


def mask_cov(q1, q2, t):
    # t interpolates between independence and either feasible Frechet endpoint.
    base = q1*q2
    both = base + (t*(min(q1,q2)-base) if t >= 0 else -t*(max(0.,q1+q2-1)-base))
    off = both/base - 1.
    return np.array([[1/q1-1, off], [off, 1/q2-1]])


def candidate_set():
    result = []
    for q in Q_GRID:
        for t in (K_GRID if q < 1 else [0.]):
            result.append(dict(family='joint', q1=q, q2=q, t=round(float(t),2), p1=None, p2=None))
    for q1 in Q_GRID:
        for q2 in Q_GRID:
            if q1 != q2:
                result.append(dict(family='ind_rates', q1=q1, q2=q2, t=0., p1=None, p2=None))
    # Rotated-axis ridge is an oracle comparison with access to the coordinate basis.
    for a in (0., .01, .05, .15, .4, 1., 3., 10., 100.):
        for b in (0., .01, .05, .15, .4, 1., 3., 10., 100.):
            result.append(dict(family='directional', q1=None, q2=None, t=None, p1=a, p2=b))
    for a in (0., .025, .05, .1, .2, .4, .7, 1., 2., 5.):
        result.append(dict(family='ridge', q1=None, q2=None, t=None, p1=a, p2=a))
    return result


def moments(x):
    return x.T@x / len(x)


def augmented(x, raw):
    return np.column_stack((x, np.ones(len(x)))) if raw else x


def risk_terms(c, maps):
    return maps.swapaxes(-1,-2) @ c @ maps


def evaluate_terms(gram, raw_gram, noise, target_basis, candidates, clean, n, keep_reps):
    # Store three-by-three polynomials averaged over runs. Multiplying by
    # [sqrt(1-u), sqrt(u), 1] on both sides evaluates every target on the path.
    d = gram.shape[-1]
    identity = np.eye(d)[None]
    v = NOISE_VARIANCE / n
    integrated, realized, primary = [], [], {}
    axis = np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
    for i, cand in enumerate(candidates):
        p = np.zeros_like(gram)
        if cand['family'] in ('joint','ind_rates'):
            p[:,:2,:2] = raw_gram * mask_cov(cand['q1'], cand['q2'], cand['t'])
        else:
            p[:,:2,:2] = axis @ np.diag([cand['p1'],cand['p2']]) @ axis.T
        normal = gram+p
        with np.errstate(invalid='raise'):
            inv = np.linalg.pinv(normal, rcond=1e-12, hermitian=True)
        bias = (inv @ gram - identity) @ target_basis
        k = np.zeros((len(gram),3,3))
        k[:,:2,:2] = risk_terms(clean, bias)
        k[:,2,2] = v * np.einsum('ij,nji->n',clean, inv@gram@inv)
        integrated.append(k.mean(0))
        errors = np.concatenate((bias,(inv@noise[:,:,None])), axis=-1)
        actual = risk_terms(clean, errors)
        realized.append(actual.mean(0))
        if keep_reps and i in keep_reps:
            primary[i] = np.einsum('au,nab,bu->nu', TRAJECTORY,actual,TRAJECTORY)
    def polynomial(coeff):
        return np.einsum('au,kab,bu->ku', TRAJECTORY,np.stack(coeff),TRAJECTORY)
    return polynomial(integrated), polynomial(realized), primary


def prepare(pair, pair_id, size, mode, h, split, candidates):
    raw = mode == 'raw_bias'
    fit_bias = mode != 'centered'
    cal = h[split['cal_idx']][:,pair]
    mean, sd = cal.mean(0), cal.std(0)
    norm = (h[:,pair]-mean)/sd
    rho = np.corrcoef(cal.T)[0,1]
    b = np.array([[1.,1.],[1.,-1.]])/np.sqrt(2) / np.sqrt([1+rho,1-rho])
    x = augmented(norm, fit_bias)
    if fit_bias:
        b = np.vstack([b,np.zeros(2)])
    val_gram = moments(x[split['val_idx']])
    cal_gram = moments(x[split['cal_idx']])
    np.testing.assert_allclose(b.T@cal_gram@b,np.eye(2), atol=1e-12)
    rng = np.random.default_rng(SEED+540+size)
    # i.i.d. with replacement from the 15k head pool, paired designs across
    # all angles/masks/feature pairs. Independence is conditional on that pool.
    draws = rng.choice(split['head_pool_idx'], size=(NREPS,size))
    subsets = x[draws]
    gram = subsets.transpose(0,2,1)@subsets/size
    mx = subsets[:,:,:2]+(mean/sd if raw else 0.)
    raw_gram = mx.transpose(0,2,1)@mx/size
    noise = (subsets.transpose(0,2,1) @ rng.normal(0,np.sqrt(NOISE_VARIANCE),
                                                   (NREPS,size,1)))[:,:,0]/size
    pred, _, _ = evaluate_terms(gram,raw_gram,noise,b,candidates,val_gram,size,False)
    masked_cal = norm[split['cal_idx']]+(mean/sd if raw else 0.)
    ideal, _, _ = evaluate_terms(cal_gram[None],moments(masked_cal)[None],
                                 np.zeros((1,x.shape[1])), b,candidates,cal_gram,size,False)
    return dict(pair=pair, pair_id=pair_id,size=size,mode=mode,mu=mean,sd=sd,rho=rho,
                gram=gram,raw_gram=raw_gram,noise=noise,b=b,pred=pred,ideal=ideal)


def eligible(candidates):
    masks = {k:[] for k in ('neg','iid','pos','fixed_cont','joint','common_iid','ind_rates','ridge','directional')}
    for i,c in enumerate(candidates):
        if c['family']=='joint':
            masks['joint'].append(i)
            if c['q1']==PRIMARY_Q:
                masks['fixed_cont'].append(i)
                name = {-1.:'neg',0.:'iid',1.:'pos'}.get(c['t'])
                if name: masks[name].append(i)
            if c['t']==0.:
                masks['common_iid'].append(i)
                masks['ind_rates'].append(i)
        else:
            masks[c['family']].append(i)
    masks['fixed_three'] = masks['neg']+masks['iid']+masks['pos']
    return masks


def choose(pred, ids):
    ids=np.asarray(ids)
    return ids[np.argmin(pred[ids],axis=0)]


def zero_crossings(curve):
    idx=np.flatnonzero(curve[:-1]*curve[1:] < 0)
    return U[idx] - curve[idx]*(U[idx+1]-U[idx])/(curve[idx+1]-curve[idx])


def verify_by_enumeration(values):
    rng = np.random.default_rng(23)
    errors = []
    mean = values.mean(0)
    centered = values-mean
    eps = rng.normal(size=len(values))
    for raw in (False, True):
        x = augmented(centered, raw)
        b = np.eye(x.shape[1], 2)
        beta = b @ TRAJECTORY[:2, 7]
        obs = x@beta + eps
        g = moments(x)
        corrupted = values if raw else centered
        for q1,q2,t in [(0.5,0.5,-1.),(0.65,0.35,0.6)]:
            candidate = dict(family='joint',q1=q1,q2=q2,t=t)
            cov = mask_cov(q1,q2,t)
            p11 = (cov[0,1]+1)*q1*q2
            h = np.zeros_like(g)
            rhs = np.zeros(len(g))
            for p,bits in zip([1-q1-q2+p11,q1-p11,q2-p11,p11],
                              [[0,0],[1,0],[0,1],[1,1]]):
                z = corrupted*np.asarray(bits)/[q1,q2]
                design = augmented(z-mean if raw else z, raw)
                h += p * moments(design)
                rhs += p * (design.T@obs / len(obs))
            w = np.linalg.solve(h,rhs)
            ans = evaluate_terms(g[None], moments(corrupted)[None],
                    (x.T@eps/len(eps))[None], b, [candidate],g, len(x),False)
            direct_loss = np.mean((x@w-x@beta)**2)
            errors.append(float(abs(ans[1][0,7]-direct_loss)))
            np.testing.assert_allclose(ans[1][0,7],direct_loss,rtol=1e-11,atol=1e-12)
    return max(errors)


def main():
    candidates=candidate_set()
    masks=eligible(candidates)
    with np.load(HERE/'mnist_rotation_train.npz') as f:
        h=f['h'].astype(float)
        split={k:f[k] for k in ('head_pool_idx','val_idx','cal_idx')}
    pairs=groups(h[split['cal_idx']])
    verify_error = verify_by_enumeration(h[split['head_pool_idx'][:31]][:,pairs[0]])
    trials=[]; predictions=[]; selections=[]
    for pair_id,pair in enumerate(pairs):
        for n in SIZES:
            for mode in ('centered', 'raw_bias', 'centered_bias') if pair_id==0 else ('centered',):
                data=prepare(pair,pair_id,n,mode,h,split,candidates)
                trials.append(data)
                common=dict(pair_id=pair_id,neuron_1=pair[0],neuron_2=pair[1],n=n,
                            feature_mode=mode,rho=data['rho'])
                for label,ids in masks.items():
                    winner=choose(data['pred'],ids)
                    for col,(u,j) in enumerate(zip(U,winner)):
                        selections.append(dict(**common,u=u,policy=label,choice=int(j),
                                               predicted_risk=data['pred'][j,col]))
                for i,c in enumerate(candidates):
                    for col,u in enumerate(U):
                        predictions.append(dict(**common,u=u,choice=i,**c,
                            predicted_conditional=data['pred'][i,col], predicted_ideal=data['ideal'][i,col]))
    pred_path=HERE/'mnist_predictions.csv'
    rows_to_csv(pred_path,predictions)
    selection_path=HERE/'mnist_choices.csv'
    rows_to_csv(selection_path,selections)
    checksum=hashlib.sha256(selection_path.read_bytes()).hexdigest()
    # The official test images have not been opened by the encoder or above code.
    images, image_hash = read_idx(DEFAULT_RAW/'t10k-images-idx3-ubyte',2051,3)
    torch.set_num_threads(2)
    model=network()
    model.load_state_dict(torch.load(HERE/'mnist_rotation_encoder.pt',weights_only=True))
    model.eval()
    test_h=forward_features(model,images).astype(float)
    eval_rows=[]; summary=[]
    for data in trials:
        n, pair, mode = data['size'],data['pair'],data['mode']
        test_x=augmented((test_h[:,pair]-data['mu'])/data['sd'],mode!='centered')
        locked = {label: choose(data['pred'], ids) for label, ids in masks.items()}
        used = set(np.concatenate(list(locked.values())).tolist())
        integrated, actual, primary=evaluate_terms(data['gram'],data['raw_gram'],data['noise'],
            data['b'],candidates,moments(test_x),n,used)
        common=dict(pair_id=data['pair_id'],neuron_1=pair[0],neuron_2=pair[1],n=n,
                    feature_mode=mode,rho=data['rho'])
        for name,ids in masks.items():
            choices=choose(data['pred'],ids)
            for col,j in enumerate(choices):
                c=candidates[j]
                delta = primary[j][:,col] - primary[locked['ind_rates'][col]][:,col]
                half_width = 1.96 * delta.std(ddof=1) / np.sqrt(NREPS)
                eval_rows.append(dict(**common,u=U[col],policy=name,choice=int(j),**c,
                    predicted=data['pred'][j,col],integrated_test=integrated[j,col],empirical_test=actual[j,col],
                    delta_vs_ind_rates=float(delta.mean()), delta_ci_lower=float(delta.mean()-half_width),
                    delta_ci_upper=float(delta.mean()+half_width)))
        pos, neg = masks['pos'][0],masks['neg'][0]
        emp=primary[pos]-primary[neg]
        observed=emp.mean(0); se=emp.std(0,ddof=1)/np.sqrt(NREPS)
        ci=np.column_stack([observed-1.96*se,observed+1.96*se])
        pred=data['pred'][pos]-data['pred'][neg]
        theory=data['ideal'][pos]-data['ideal'][neg]
        inte=integrated[pos]-integrated[neg]
        rng=np.random.default_rng(SEED+991)
        boot=rng.multinomial(NREPS,np.full(NREPS,1./NREPS),size=600)@emp/NREPS
        roots=[z[0] for z in map(zero_crossings,boot) if len(z)==1]
        comparison=dict(**common,u=U.tolist(),empirical_pos_minus_neg=observed.tolist(),
            paired_95=ci.tolist(),predicted_pos_minus_neg=pred.tolist(),
            ideal_pos_minus_neg=theory.tolist(),integrated_test_pos_minus_neg=inte.tolist(),
            roots_predicted=zero_crossings(pred).tolist(),roots_ideal=zero_crossings(theory).tolist(),
            roots_integrated=zero_crossings(inte).tolist(),roots_empirical=zero_crossings(observed).tolist(),
            bootstrap_single_crossing_fraction=len(roots)/len(boot),
            bootstrap_root_ci=np.quantile(roots,[.025,.975]).tolist() if roots else [],
            fixed_three_held_out_winners=[int(k) for k in choose(actual,masks['fixed_three'])],
            fixed_three_predicted_winners=[int(k) for k in choose(data['pred'],masks['fixed_three'])],
            mask_indices={name:int(masks[name][0]) for name in ('neg','iid','pos')})
        # E_noise contrast is A(1-u)+B*u+K*sqrt(u(1-u)).
        # Changing the relative sign of the two signal coordinates negates K.
        for label,curve in [('pred',pred),('ideal',theory),('test_integrated',inte)]:
            A, B = curve[0], curve[-1]
            K = 2*curve[len(U)//2]-A-B
            reconstruction = A*(1-U)+B*U+K*np.sqrt(U*(1-U))
            np.testing.assert_allclose(curve,reconstruction,atol=2e-13)
            comparison[label+'_cross_term_K'] = float(K)
            comparison[label+'_max_reconstruction_error'] = float(np.max(abs(curve-reconstruction)))
            for factor, suffix in ((1.,'same'),(-1.,'opposite')):
                if A*B<0:
                    roots=np.roots([B,factor*K,A])
                    t=next(t for t in roots if t>0)
                    comparison[label+'_exact_root_'+suffix] = float(t*t/(1+t*t))
        summary.append(comparison)
    rows_to_csv(HERE/'mnist_evaluation.csv',eval_rows)
    meta=dict(encoder_seed=SEED,encoder_epochs=EPOCHS,experiment_seed=SEED+540,
       repeats=NREPS,n=list(SIZES),noise_variance=NOISE_VARIANCE,primary_keep=PRIMARY_Q,
       train_pool=15000,calibration=5000,validation=5000,official_test=10000,
       test_images_sha256=image_hash,selection_sha256=checksum,
       explicit_mask_enumeration_max_abs_error=verify_error,
       prediction_sha256=hashlib.sha256(pred_path.read_bytes()).hexdigest(),
       grid=dict(q=Q_GRID,t=K_GRID.tolist()),pairs=pairs,experiments=summary)
    (HERE/'mnist_summary.json').write_text(json.dumps(meta,indent=2)+'\n')
    for s in summary:
        print({k:s[k] for k in ('pair_id','feature_mode','n','rho','roots_predicted','roots_empirical',
                                    'bootstrap_root_ci','bootstrap_single_crossing_fraction')},flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
