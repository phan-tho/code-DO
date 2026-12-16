"""Certify a pair coupling relative to an independent rate selected on the same labels."""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import f
from threadpoolctl import threadpool_limits

import experiment as pilot


HERE = Path(__file__).resolve().parent
RATES = np.array(pilot.RATE_GRID)
SUBSPACES = len(pilot.PAIRS) * int(np.sum(RATES < 1))
BATCH = 120


def coupled_fits(G, q):
    """Return linear fit maps ordered by pair, then position in its feasible interval."""
    a = 1/q - 1
    penalty = a*np.diag(np.diag(G))
    base = G + penalty
    mats = [base.copy()]
    for i, j in pilot.PAIRS:
        for t in pilot.H:
            # t interpolates from independence to either Frechet endpoint.
            covariance = t * (a if t >= 0 else min(1., a*a))
            both_keep = q*q*(1 + covariance)
            assert max(0., 2*q-1)-1e-12 <= both_keep <= q+1e-12
            mat = base.copy()
            mat[i,j] += covariance*G[i,j]
            mat[j,i] += covariance*G[i,j]
            mats.append(mat)
    return np.stack([np.linalg.solve(mat, G) for mat in mats])


def literal_check(G, fits):
    """A direct expectation of the masked Gram at a non-half keep probability."""
    i,j = pilot.PAIRS[0]
    for q in (.25, .85):
        for t in (-1., 1.):
            both_keep = max(0.,2*q-1) if t < 0 else q
            weights = (1-2*q+both_keep, q-both_keep, q-both_keep, both_keep)
            masked = np.zeros_like(G)
            for bits,w in zip(((0,0),(0,1),(1,0),(1,1)), weights):
                m = np.ones(len(G))
                m[[i,j]] = np.array(bits)/q
                masked += w*(m[:,None]*G*m[None,:])
            others = [a for a in range(len(G)) if a not in (i,j)]
            masked[others,others] += (1/q-1)*np.diag(G)[others]
            idx = 1 if t < 0 else len(pilot.H)
            np.testing.assert_allclose(np.linalg.solve(masked,G), fits[q][idx], atol=1e-12)


def metrics_for_cell(n, name, beta, noise, sd, Ginv, C, rates, adjustments, fixed_baseline):
    z = beta + noise
    baseline_loss = np.empty(len(z))
    certified_loss = np.empty(len(z))
    switched = np.zeros(len(z),dtype=bool)
    covered = np.ones(len(z),dtype=bool)
    oracle_gain = np.zeros(len(z))
    plugin_gain = np.zeros(len(z))
    cp = np.sqrt(2*f.ppf(1-pilot.DELTA/SUBSPACES, 2,n-pilot.P))
    fitted = z @ rates.transpose(0,2,1)
    error = fitted-z
    divergence = np.einsum("ij,kjl,li->k",C,rates,Ginv)
    sure = np.sum((error@C)*error,axis=-1) + 2 * sd[None,:]**2/n * divergence[:,None]
    which = np.argmin(sure, axis=0)
    empirical = C @ Ginv @ C
    for k,q in enumerate(RATES):
        indices = np.flatnonzero(which == k)
        for start in range(0,len(indices),BATCH):
            ids = indices[start:start+BATCH]
            base = fitted[k,ids]
            base_err = base-beta
            baseline_loss[ids] = np.sum((base_err@C)*base_err,axis=-1)
            if q == 1.:
                certified_loss[ids] = baseline_loss[ids]
                continue
            fits = z[ids] @ adjustments[q].transpose(0,2,1)
            d = fits-base
            np.testing.assert_allclose(d[0], 0., atol=2e-13)
            d[0] = 0.
            dc = d @ C
            score = np.sum(dc*d,axis=-1) + 2*np.sum(dc*(base-z[ids]),axis=-1)
            true_contrast = np.sum(dc*d,axis=-1) + 2*np.sum(dc*base_err,axis=-1)
            radius = (2*cp/np.sqrt(n))*sd[ids]*np.sqrt(np.maximum(np.sum((d@empirical)*d,axis=-1),0.))
            oracle_gain[ids] = -np.min(true_contrast,axis=0)
            plugin_gain[ids] = -true_contrast[np.argmin(score,axis=0),np.arange(len(ids))]
            winner = np.argmin(score+radius,axis=0)
            switched[ids] = winner != 0
            certified_loss[ids] = baseline_loss[ids] + true_contrast[winner,np.arange(len(ids))]
            covered[ids] = np.all(np.abs(true_contrast-score) <= radius+1e-12,axis=0)
    np.testing.assert_allclose(baseline_loss.mean(), fixed_baseline, atol=1e-12)
    gain = baseline_loss - certified_loss
    row = dict(n=n,scenario=name,replicates=len(z),subspaces=SUBSPACES,critical=cp,
               tuned_iid_risk=baseline_loss.mean(),certified_risk=certified_loss.mean(),
               mean_paired_gain=gain.mean(),gain_mc_se=gain.std(ddof=1)/np.sqrt(len(gain)),
               switched=switched.mean(),harm_fraction=(gain < -1e-12).mean(),
               chosen_rate_grid_coverage=covered.mean(),realized_grid_oracle_gain=oracle_gain.mean(),
               plugin_mean_gain=plugin_gain.mean(),plugin_harm_fraction=(plugin_gain < -1e-12).mean())
    row.update({f"fraction_q_{q:g}": float(np.mean(which == j)) for j,q in enumerate(RATES)})
    return row


def main():
    G,C = pilot.moments()
    Ginv = np.linalg.inv(G)
    _,A,rates,_ = pilot.candidates(G)
    adjustments = {q:coupled_fits(G,q) for q in RATES if q < 1.}
    literal_check(G, adjustments)
    np.testing.assert_allclose(adjustments[.5], A)
    with (HERE/"results.csv").open() as file:
        prior = {(int(row["n"]), row["scenario"]): float(row["mean_risk"])
                 for row in csv.DictReader(file) if row["method"] == "tuned_iid"}
    rows = []
    for n in pilot.SIZES:
        rng = np.random.default_rng(pilot.SEED+n)
        noise = rng.normal(size=(pilot.DRAWS,pilot.P)) @ np.linalg.cholesky(Ginv).T * np.sqrt(pilot.SIGMA2/n)
        sd = np.sqrt(pilot.SIGMA2*rng.chisquare(n-pilot.P,size=pilot.DRAWS)/(n-pilot.P))
        for name, _, beta in pilot.policies(n,G,Ginv,C,A):
            row = metrics_for_cell(n,name,beta,noise,sd,Ginv,C,rates,adjustments,prior[n,name])
            print(n,name,"gain",round(row["mean_paired_gain"],7),"switch",
                  row["switched"],"harm",row["harm_fraction"],flush=True)
            rows.append(row)
    with (HERE/"tuned_reference.csv").open("w",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
