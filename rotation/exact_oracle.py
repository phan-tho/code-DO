"""Matched-design rotation of a synthetic two-neuron regression target.

The four population inputs have mean zero and fixed unit second moments.
Minimization is for empirical squared loss integrated over the Bernoulli mask.
Only training-label noise changes from one fit to the next. See exact_checks.json.
"""
import csv
from pathlib import Path
import json
import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import brentq, minimize_scalar

ROOT = Path(__file__).resolve().parent
N, R, SIGMA2, SIGNAL, Q = 40, .8, 8., 1., .5
V, REPS, SEED = SIGMA2 / N, 40000, 859237
G = np.array([1 + R, 1 - R])
BASIS = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
RAW_G = BASIS @ np.diag(G) @ BASIS.T
US = np.linspace(0, 1, 201)


def write_rows(filename, rows):
    with (ROOT / filename).open('w', newline='') as handle:
        out = csv.DictWriter(handle, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def beta(u):
    return np.sqrt(SIGNAL * np.array([1 - u, u]) / G)


def risk(u, lam):
    """Clean excess prediction error averaged over training-label noise."""
    lam = np.asarray(lam)
    return np.sum(G * (lam ** 2 * beta(u) ** 2 + V * G) / (G + lam) ** 2, axis=-1)


def risk_q(u, q, k):
    if q == 0:
        return SIGNAL
    a = (1 - q) / q
    return risk(u, a + R * np.array([k, -k]))


def fixed_q_candidates(u):
    """All stationary points from the quartic numerator of dR/dh, plus endpoints."""
    a = (1-Q)/Q
    p = Polynomial([a, R*a])
    m = Polynomial([a, -R*a])
    b2 = beta(u) ** 2
    score = G[0]**2 * (p*b2[0] - V) * (m+G[1])**3 - G[1]**2 * (m*b2[1] - V) * (p+G[0])**3
    roots = [z.real for z in score.roots() if abs(z.imag) < 1e-8 and -1 < z.real < 1]
    return [(risk_q(u, Q, a*h), h) for h in [-1., 1.] + roots]


def profile_minimum(f, lb=0., ub=1., mesh=129):
    """Refine every grid-detected local minimum and both boundaries."""
    grid = np.linspace(lb, ub, mesh)
    vals = np.array([f(x) for x in grid])
    candidates = [(vals[0], lb), (vals[-1], ub)]
    for i in np.flatnonzero((vals[1:-1] <= vals[:-2]) & (vals[1:-1] < vals[2:])) + 1:
        opt = minimize_scalar(f, bounds=(grid[i-1], grid[i+1]), method="bounded",
                              options={"xatol":1e-13})
        candidates.append((opt.fun, opt.x))
    return min(candidates)


def free_joint(u, iid):
    """Every stationary solution in the interior is the directional oracle.

    Other minima must fall on q=0, q=1, k=a, or the two branches of the
    lower Frechet boundary k=-min(1,a^2). Include iid as an explicit check.
    """
    options = [(iid[0], iid[1], 0.)]
    # Shared masks shrink both directions by q. Their optimum is explicit.
    q_shared = SIGNAL/(SIGNAL + 2*V)
    options.append((risk_q(u, q_shared, (1-q_shared)/q_shared), q_shared, 1.))
    def negative(q):
        if q == 0:
            return SIGNAL
        a = (1-q)/q
        return risk_q(u, q, -min(1., a*a))
    for left, right in [(0., .5), (.5, 1.)]:
        value, q = profile_minimum(negative, left, right)
        a = (1-q)/q if q else np.inf
        h = -min(1., a*a)/a if np.isfinite(a) and a else 0.
        options.append((value, q, h))
    if 0 < u < 1:
        lam = V / beta(u)**2
        a, k = np.mean(lam), (lam[0] - lam[1])/(2*R)
        if -min(1.,a*a) <= k <= a:
            options.append((risk(u, lam), 1/(1+a), k/a))
    return min(options)


def independent_hetero(u):
    """Profile heterogeneous independent keep rates q1,q2 over the closed square.

    R is quadratic in the symmetric inverse regularized Gram B. For fixed q2,
    B is affine in s=q1/(1-r^2*q1*q2); optimize this scalar quadratic exactly.
    """
    raw_beta = BASIS @ beta(u)
    mean_score = RAW_G @ raw_beta
    qq = np.outer(mean_score, mean_score) + V*RAW_G
    def profile(q2):
        B0 = np.array([[0., 0.], [0., q2]])
        direction = np.array([1., -R*q2])
        dd = np.outer(direction, direction)
        d = R**2*q2
        linear = 2*np.trace(RAW_G @ dd @ (qq @ B0 - np.outer(mean_score, raw_beta)))
        quad = (direction @ RAW_G @ direction) * (direction @ qq @ direction)
        s = np.clip(-linear/(2*quad), 0., 1/(1-d))
        B = B0 + s*dd
        bias = B @ mean_score - raw_beta
        value = bias @ RAW_G @ bias + V*np.trace(RAW_G @ B @ RAW_G @ B)
        return value, s/(1+d*s)
    val, q2 = profile_minimum(lambda q: profile(q)[0])
    return val, profile(q2)[1], q2


def directional_oracle(u):
    # Per-mode signal energy and unregularized prediction variance are S_s and V.
    energy = SIGNAL * np.array([1-u, u])
    return np.sum(V * energy/(V + energy))


def verify_design(X):
    np.testing.assert_allclose(X.T @ X / N, RAW_G, atol=3e-15)
    np.testing.assert_allclose(X.mean(axis=0), 0, atol=1e-15)
    y = np.linspace(-.8,1.,N)
    for q, h in [(.5,-1.),(.5,.3),(.8,-.2),(.35,.1),(.999,.7)]:
        a = (1-q)/q
        p11 = q*q + h*q*(1-q)
        probs = [1-2*q+p11, q-p11, q-p11, p11]
        lhs = np.zeros((2,2))
        rhs = np.zeros(2)
        assert min(probs) > -1e-15
        for (i,j), prob in zip([(0,0),(0,1),(1,0),(1,1)], probs):
            z = X * np.array([i,j]) / q
            lhs += prob * z.T @ z / N
            rhs += prob * z.T @ y / N
        penalty = np.array([[a,R*h*a],[R*h*a,a]])
        np.testing.assert_allclose(lhs, RAW_G+penalty, atol=2e-15)
        np.testing.assert_allclose(rhs, X.T@y/N, atol=2e-15)


def empirical_checks(X, curves):
    rng = np.random.default_rng(SEED)
    epsilon = rng.normal(scale=np.sqrt(SIGMA2), size=(REPS,N))
    # Z.T@y/n = G*beta + Z.T@epsilon/n; the same actual draws of noisy labels
    # enter all policies, which allows paired uncertainty on each difference.
    z = X @ BASIS
    noisy_score = epsilon @ z / N
    rows = []
    for c in curves:
        u = c["u"]
        b = beta(u)
        score = b*G + noisy_score
        realized = {}
        for label,h in [("opposed",-1.),("iid",0.),("shared",1.),("continuous",c["h_fixed_opt"])]:
            lambdas = (1-Q)/Q * (1 + R*np.array([h,-h]))
            w = score/(G+lambdas)
            realized[label] = ((w-b)**2 * G).sum(axis=1)
        row = {"u":u}
        for name, values in realized.items():
            row[f"empirical_{name}"] = values.mean()
            row[f"se_{name}"] = values.std(ddof=1)/np.sqrt(REPS)
        for name, values in [("shared_minus_opposed", realized["shared"] - realized["opposed"]),
                             ("iid_minus_continuous", realized["iid"] - realized["continuous"])]:
            row[f"empirical_{name}"] = values.mean()
            row[f"se_{name}"] = values.std(ddof=1)/np.sqrt(REPS)
        rows.append(row)
    return rows


def sensitivity_grid():
    """Test the 50% endpoint crossing at twelve sample-size/correlation settings."""
    replications = 20000
    random = np.random.default_rng(SEED + 1)
    rows = []
    for n in [8, 20, 40, 160]:
        signs = np.tile([[1.,1.],[1.,-1.],[-1.,1.],[-1.,-1.]], (n//4,1))
        noise_projection = random.normal(0, np.sqrt(SIGMA2), size=(replications,n)) @ signs / n
        for r in [.2, .5, .8]:
            g = np.array([1+r,1-r])
            threshold = (2-r)/4 - r*SIGMA2/(2*n*SIGNAL)
            def compare(u):
                truth = np.sqrt(SIGNAL*np.array([1-u,u]) / g)
                score = g*truth + np.sqrt(g)*noise_projection
                shared = score/(2*g)
                opposed = score/2
                return (((shared-truth)**2 - (opposed-truth)**2)*g).sum(axis=1)
            left, right = compare(0), compare(1)
            observed = brentq(lambda u: compare(u).mean(), 0, 1) if left.mean()*right.mean()<0 else ''
            rows.append(dict(n=n, r=r, sigma2=SIGMA2, signal=SIGNAL, replicates=replications,
                             threshold=threshold, crossing_on_unit_interval=0 < threshold < 1,
                             observed_crossing=observed,
                             theory_shared_minus_opposed_sum=SIGNAL*r*threshold,
                             observed_shared_minus_opposed_sum=left.mean(),
                             se_sum=left.std(ddof=1)/np.sqrt(replications),
                             theory_shared_minus_opposed_difference=SIGNAL*r*(threshold-1),
                             observed_shared_minus_opposed_difference=right.mean(),
                             se_difference=right.std(ddof=1)/np.sqrt(replications)))
    write_rows("exact_sensitivity.csv", rows)


def main():
    # The clean test distribution is exactly uniform over these four support points.
    fixed_z = np.tile(np.array([[1,1],[1,-1],[-1,1],[-1,-1]]), (N//4,1)) * np.sqrt(G)
    X = fixed_z @ BASIS.T
    verify_design(X)
    curves, surface = [], []
    for u in US:
        fixed = min(fixed_q_candidates(u))
        iid = profile_minimum(lambda q: risk_q(u,q,0))
        free = free_joint(u,iid)
        hetero = independent_hetero(u)
        oracle = directional_oracle(u)
        assert oracle <= free[0]+1e-12 <= iid[0]+2e-12
        assert hetero[0] <= iid[0]+1e-10
        ngrid = np.linspace(-1,1,101)
        risk_grid = risk(u, 1 + R * np.column_stack((ngrid,-ngrid)))
        assert fixed[0] <= risk_grid.min()+1e-12
        surface.extend(dict(u=u,h=h,risk=x) for h,x in zip(ngrid,risk_grid))
        curves.append(dict(u=u, fixed_opposed=risk_q(u,Q,-1),
                           fixed_iid=risk_q(u,Q,0),fixed_shared=risk_q(u,Q,1),
                           h_fixed_opt=fixed[1],risk_fixed_opt=fixed[0], q_iid_opt=iid[1],
                           risk_tuned_iid=iid[0], risk_tuned_ridge=iid[0],
                           q_joint_opt=free[1], h_joint_opt=free[2], risk_tuned_joint=free[0],
                           q1_indep_opt=hetero[1], q2_indep_opt=hetero[2],risk_tuned_hetero=hetero[0],
                           risk_directional=oracle,risk_dense=2*V))
    # Commit analytic predictions before drawing noisy training replicates.
    write_rows("exact_curve.csv",curves)
    write_rows("exact_surface.csv",surface)
    mc = empirical_checks(X, curves)
    write_rows("exact_mc.csv",mc)
    def local_contrast(u):
        candidates = fixed_q_candidates(u)
        negative = min(x for x,h in candidates if h < 0)
        positive = min(x for x,h in candidates if h > 0)
        return negative - positive
    switch = brentq(local_contrast,.225,.25,xtol=1e-14)
    solution = fixed_q_candidates(switch)
    best = min(x for x,h in solution)
    critical = [h for x,h in solution if x < best+1e-10]
    def cross(h1,h2):
        return brentq(lambda u: risk_q(u,Q,h1)-risk_q(u,Q,h2),0.,1.)
    def mc_zero():
        ds = [c["empirical_shared_minus_opposed"] for c in mc]
        return float(np.interp(0., ds[::-1], US[::-1]))
    checks = dict(n=N,rho=R,keep_fixed=Q,noise_variance=SIGMA2,signal_variance=SIGNAL,
                  signal_axis="Fraction of clean signal variance in difference direction. Positive coefficients in both eigenmodes.",
                  population="Uniform on four mean-zero sign points, fixed design with equal replication, test noiseless, average over training-label noise",
                  mc_seed=SEED,mc_fits=REPS,paired_across="u and masks; intervals conditional on fixed design",
                  exact_endpoint_crossing=cross(-1,1),opposed_iid_crossing=cross(-1,0),
                  iid_shared_crossing=cross(0,1),unrestricted_fixed_q_sign_switch=switch,
                  switch_optimal_h=critical,mc_interpolated_endpoint_crossing=mc_zero(),
                  max_absolute_mc_error_fixed_risks=max(abs(m["empirical_"+key]-c["fixed_"+key])
                    for c,m in zip(curves,mc) for key in ["shared","opposed","iid"]),
                  max_std_errors_paired_endpoint=max(abs((m["empirical_shared_minus_opposed"]-(c["fixed_shared"]-c["fixed_opposed"]))/m["se_shared_minus_opposed"]) for c,m in zip(curves,mc)),
                  scope="Oracle reference policies know signal strengths and population Gram. Heterogeneous independent q1,q2 include zero as a limiting coordinate deletion. A scalar ridge and common-rate independent dropout coincide here.")
    (ROOT/"exact_checks.json").write_text(json.dumps(checks,indent=2)+'\n')
    sensitivity_grid()
    print(json.dumps(checks,indent=2))

if __name__ == "__main__":
    main()
