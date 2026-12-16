"""Paired fixed-design experiment for certification of a continuous pair coupling."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import f
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
SEED = 117914
P = 12
SIZES = (32, 128, 512)
SIGMA2 = 2.
DELTA = .05
DRAWS = 2500
Q = .5
PAIRS = ((0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (6, 7))
H = np.r_[np.linspace(-1., -.05, 20), np.linspace(.05, 1., 20)]
RATE_GRID = (.25, .5, .7, .85, .95, .99, 1.)


def moments():
    # Within-pair shared factors and two factors loading across multiple pairs.
    loads = np.zeros((P, 2 + P//2))
    for j in range(P):
        loads[j, j//2 + 2] = .8
        loads[j, 0] = .28 if j % 4 != 3 else -.25
        loads[j, 1] = .32 * np.cos(.7*j)
    G = loads @ loads.T + np.diag(np.linspace(.18, .32, P))
    sd = np.sqrt(np.diag(G))
    G = G / np.outer(sd, sd)
    # Test second moment is explicitly known, positive definite, and shifted.
    direction = np.sin(np.arange(P) + .4)
    scale = np.linspace(.87, 1.19, P)
    C = (G + .12*np.outer(direction, direction)) * np.outer(scale, scale)
    return G, C


def candidates(G):
    baseline = G + np.diag(np.diag(G)) * (1/Q - 1)
    A0 = np.linalg.solve(baseline, G)
    A = [A0]
    for i, j in PAIRS:
        for h in H:
            normal = baseline.copy()
            normal[i,j] += (1/Q-1)*h*G[i,j]
            normal[j,i] = normal[i,j]
            A.append(np.linalg.solve(normal, G))
    rates = [np.linalg.solve(G + np.diag(np.diag(G))*(1/q-1), G) for q in RATE_GRID]
    return A0, np.stack(A), np.stack(rates), baseline


def signal(u, G):
    # u is the isolated pair's training signal fraction. Correlated nuisance
    # contributions remain present, so u need not equal a marginal test fraction.
    pair = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
    a = np.zeros(P)
    a[:2] = pair @ np.sqrt(np.array([1-u, u]) / np.array([1+G[0,1], 1-G[0,1]]))
    b = np.zeros(P)
    b[2:] = .25 * np.cos(.92*np.arange(P-2))
    return a + b


def theory_risk(A, beta, Ginv, C, n):
    bias = (A-np.eye(len(beta)))@beta
    variance = (SIGMA2/n)*np.trace(C @ A @ Ginv @ A.T)
    return bias @ C @ bias + variance


def policies(n, G, Ginv, C, A):
    def contrast(u):
        b = signal(u, G)
        return theory_risk(A[1], b, Ginv, C, n) - theory_risk(A[len(H)], b, Ginv, C, n)
    assert contrast(0)*contrast(1) < 0
    tie = brentq(contrast, 0., 1.)
    return [("pure_sum", 0., signal(0.,G)), ("near_endpoint_tie",tie,signal(tie,G)),
            ("pure_difference",1.,signal(1.,G)), ("noise_only",None,np.zeros(P))]


def direct_check(G, C, baseline, A0, A):
    rng = np.random.default_rng(SEED+1)
    n = SIZES[0]
    random_design = rng.normal(size=(n, P))
    ortho, _ = np.linalg.qr(random_design-random_design.mean(0))
    X = np.sqrt(n)*ortho @ np.linalg.cholesky(G).T
    np.testing.assert_allclose(X.T@X/n, G, atol=1e-12)
    y = X@signal(.3, G) + rng.normal(scale=np.sqrt(SIGMA2), size=n)
    ols = np.linalg.lstsq(X,y,rcond=None)[0]
    ai, aj = PAIRS[0]
    i = len(H)
    # Integrate this two-unit endpoint exactly; other independent variances are diagonal.
    lhs = np.zeros_like(G)
    rhs = np.zeros(P)
    for bit in (0,1):
        mask = np.ones(P)
        mask[[ai,aj]] = bit/Q
        masked = X*mask
        lhs += .5*masked.T@masked/n
        rhs += .5*masked.T@y/n
    idx = [i for i in range(P) if i not in (ai,aj)]
    lhs[idx,idx] += np.diag(G)[idx]*(1/Q-1)
    np.testing.assert_allclose(np.linalg.solve(lhs,rhs), A[i]@ols, atol=1e-12)
    U = np.linalg.solve(baseline,np.eye(P)[:,[ai,aj]])
    contrasts = (A[1:1+len(H)]-A0).transpose(1,0,2).reshape(P,-1)
    np.testing.assert_allclose(U@np.linalg.pinv(U)@contrasts,contrasts,atol=1e-12)
    d0, dh = A0-np.eye(P), A[i]-np.eye(P)
    W = dh.T@C@dh - d0.T@C@d0
    return dict(rank_displacement_span=int(np.linalg.matrix_rank(contrasts,tol=1e-10)),
                rank_expected_bias_contrast=int(np.linalg.matrix_rank(W,tol=1e-10)),
                rank_bias_contrast_singular_values=np.linalg.svd(W,compute_uv=False).tolist())


def run_cell(n, name, u, beta, Ginv, C, A, rates, ols_noise, sigma_hat):
    # The OLS and residual SD draws are exact sufficient statistics of n noisy labels.
    local_crit = np.sqrt(2*f.ppf(1-DELTA,2,n-P))
    multi_crit = np.sqrt(2*f.ppf(1-DELTA/len(PAIRS),2,n-P))
    Ginv_metric = C@Ginv@C
    trace_rates = np.einsum("ij,kjl,li->k",C,rates,Ginv)
    selected = {s:[] for s in ["certified","first_pair_certified","plugin","grid_oracle",
                                "tuned_iid","dense","baseline"]}
    decisions = {s:[] for s in selected}
    coverage = []
    local_coverage = []
    for start in range(0,DRAWS,100):
        noise = ols_noise[start:start+100]
        sd = sigma_hat[start:start+100]
        z = beta + noise
        fits = z @ A.transpose(0,2,1)
        dw = fits - fits[0]
        baseline_err = fits[0]-beta
        base_loss = np.sum((baseline_err@C)*baseline_err,axis=-1)
        dw_C = dw@C
        pure = np.sum(dw_C*dw,axis=-1)
        actual = pure + 2*np.sum(dw_C*baseline_err,axis=-1)
        estimate = pure + 2*np.sum(dw_C*(fits[0]-z),axis=-1)
        scale = (2/np.sqrt(n))*sd*np.sqrt(np.maximum(0.,np.sum((dw@Ginv_metric)*dw,axis=-1)))
        radius = multi_crit*scale
        coverage.extend(np.all(np.abs(actual-estimate) <= radius+1e-12,axis=0))
        local_coverage.extend(np.all(np.abs(actual[:1+len(H)]-estimate[:1+len(H)])
                                    <= local_crit*scale[:1+len(H)]+1e-12,axis=0))
        idx = np.arange(len(z))
        rules = {"certified":np.argmin(estimate+radius,axis=0),
                 "first_pair_certified":np.argmin((estimate+local_crit*scale)[:1+len(H)],axis=0),
                 "plugin":np.argmin(estimate,axis=0),
                 "grid_oracle":np.argmin(actual,axis=0)}
        for rule, policy in rules.items():
            selected[rule].extend(base_loss+actual[policy,idx])
            decisions[rule].extend(policy!=0)
        fits_iid = z @ rates.transpose(0,2,1)
        err = fits_iid-z
        sure = np.sum((err@C)*err,axis=-1)+2*(sd**2/n)*trace_rates[:,None]
        best_iid = np.argmin(sure,axis=0)
        err = fits_iid[best_iid,idx]-beta
        selected["tuned_iid"].extend(np.sum((err@C)*err,axis=-1))
        decisions["tuned_iid"].extend(np.array(RATE_GRID)[best_iid]!=Q)
        selected["dense"].extend(np.sum((noise@C)*noise,axis=-1))
        selected["baseline"].extend(base_loss)
    base = np.asarray(selected["baseline"])
    def metrics(rule):
        losses = np.asarray(selected[rule])
        gain = base-losses
        return dict(mean_risk=float(losses.mean()), mean_gain=float(gain.mean()),
                    gain_mc_se=float(gain.std(ddof=1)/np.sqrt(DRAWS)),
                    harmed_fraction=float(np.mean(gain < -1e-12)),
                    switched=float(np.mean(decisions[rule])) if decisions[rule] else None)
    return dict(n=n, scenario=name, pair_difference_fraction=u,
                simultaneous_coverage=float(np.mean(coverage)), single_pair_coverage=float(np.mean(local_coverage)),
                simultaneous_critical=float(multi_crit), single_pair_critical=float(local_crit),
                methods={key:metrics(key) for key in selected})


def main():
    G,C = moments()
    Ginv = np.linalg.inv(G)
    A0,A,rates,baseline = candidates(G)
    checks = direct_check(G,C,baseline,A0,A)
    rows = []
    for n in SIZES:
        rng = np.random.default_rng(SEED+n)
        ols_noise = rng.normal(size=(DRAWS,P)) @ np.linalg.cholesky(Ginv).T * np.sqrt(SIGMA2/n)
        sigma_hat = np.sqrt(SIGMA2*rng.chisquare(n-P,size=DRAWS)/(n-P))
        for name,u,beta in policies(n,G,Ginv,C,A):
            rows.append(run_cell(n,name,u,beta,Ginv,C,A,rates,ols_noise,sigma_hat))
    results = dict(protocol=dict(seed=SEED, p=P, n=SIZES, trials=DRAWS, familywise_alpha=DELTA,
                                 variance=SIGMA2, q=Q, predeclared_pairs=PAIRS, h_grid=H.tolist(),
                                 iid_rate_grid=RATE_GRID, train_gram=G.tolist(), population_gram=C.tolist(),
                                 noise="Fixed full rank centered X, zero known intercept, Gaussian labels; OLS and residual SD simulated exactly. Paired across targets at each n.",
                                 target="Population conditional mean is linear. Empirical clean risk integrates exactly over the known shifted population covariance. Root scenarios tie only the two fixed first-pair endpoints in training-noise-averaged risk.",
                                 selector="Minimize UCB relative to iid q=.5, including iid as an option. F radius uses two degrees of freedom and Bonferroni over six pairs, uniformly over h. The numerical risk check uses 40 h per pair; the theorem covers the continuum.",
                                 source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
                   checks=checks, cells=rows)
    (HERE/"results.json").write_text(json.dumps(results,indent=2)+"\n")
    csv_rows = []
    for row in rows:
        for name,metrics in row["methods"].items():
            csv_rows.append({**{k:v for k,v in row.items() if k!="methods"},"method":name,**metrics})
    with (HERE/"results.csv").open("w",newline="") as out:
        writer = csv.DictWriter(out, fieldnames=csv_rows[0].keys())
        writer.writeheader()
        writer.writerows(csv_rows)
    print(json.dumps(checks))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
