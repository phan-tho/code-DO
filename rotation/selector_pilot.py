"""Finite-label experiment for choosing dropout dependence from a rotated target.

Run with Python 3.11, NumPy and threadpoolctl. All model selection is from the
observed labels. Gaussian sufficient statistics give exactly the same law as
fitting 40 (or 160) labels on the fixed full-rank two-column design.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits


OUT = Path(__file__).resolve().parent
R = 0.8
G = np.array([1.0 + R, 1.0 - R])
U = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
NOISE_VARIANCE = 8.0
SIZES = (40, 160)
FRACTIONS = np.linspace(0, 1, 21)
REPLICATES = 16384
SEED = 428193
# Rate grids are shared across the relevant methods. Very large finite penalty
# approximates q -> 0 without evaluating inverted masks with q exactly zero.
PENALTIES = np.unique(np.r_[0, np.geomspace(0.003, 300, 20), .05, .1, .2, .5, 1., 2., 4., 1e5])
BLOCK = 1024


def make_candidate(a1, a2, kappa):
    # P in raw coordinates, converted to the orthonormal sum/difference basis.
    penalty = np.array([[a1, R * kappa], [R * kappa, a2]])
    system = np.diag(G) + U.T @ penalty @ U
    root = np.diag(np.sqrt(G))
    return root @ np.linalg.solve(system, root)


def candidate_sets():
    collections = {}
    def register(name, entries):
        specs = np.asarray(entries, dtype=float)
        matrices = np.stack([make_candidate(*entry) for entry in specs])
        collections[name] = specs, matrices
    register('fixed_three', [(1, 1, k) for k in (0, -1, 1)])
    for name, k in [('fixed_opposed', -1), ('fixed_iid', 0), ('fixed_shared', 1)]:
        register(name, [(1, 1, k)])
    register('no_dropout', [(0, 0, 0)])
    register('uniform', [(a, a, 0) for a in PENALTIES])
    register('unequal_iid', [(a, b, 0) for a in PENALTIES for b in PENALTIES])
    joint = []
    for a in PENALTIES:
        # For equal q=1/(1+a), Cov(m1/q,m2/q) lies in [-min(1,a²),a].
        low = -min(1.0, a*a)
        kappas = np.unique(np.r_[np.linspace(low, 0, 6), np.linspace(0, a, 6)])
        joint.extend((a, a, k) for k in kappas)
    register('joint', joint)
    return collections


def observations(n):
    # An orthonormal rotation of the n-dimensional label noise splits it into
    # two observation errors and n-2 independent residual components.
    rng = np.random.default_rng(SEED + n)
    noise = rng.standard_normal((REPLICATES, n))
    residual_v = np.mean(noise[:, 2:] ** 2, axis=1) * NOISE_VARIANCE / n
    coordinate_errors = noise[:, :2] * np.sqrt(NOISE_VARIANCE / n)
    return coordinate_errors, residual_v


def sufficient_scores(z, vhat):
    return np.column_stack((z[:, 0]**2, 2*z[:, 0]*z[:, 1], z[:, 1]**2, 2*vhat))


def choose(z, vhat, matrices):
    # Compare SURE = ||(A-I)z||² + 2*vhat*tr(A) - 2*vhat.
    # The common constant can be discarded. Each fixed A has unbiased SURE;
    # evaluating the chosen A still needs its actual predictive loss.
    left = matrices - np.eye(2)
    quad = left.transpose(0, 2, 1) @ left
    basis = np.stack((quad[:, 0, 0], quad[:, 0, 1], quad[:, 1, 1],
                      np.trace(matrices, axis1=1, axis2=2)))
    moments = sufficient_scores(z, vhat)
    result = np.empty(len(z), dtype=np.uint16)
    for first in range(0, len(z), BLOCK):
        block = slice(first, first+BLOCK)
        result[block] = np.argmin(moments[block] @ basis, axis=1)
    return result


def select_all(candidates):
    selected = {}
    for n in SIZES:
        errors, vhat = observations(n)
        for i, u in enumerate(FRACTIONS):
            z = errors + np.sqrt([1-u, u])
            for name, (_, matrices) in candidates.items():
                if len(matrices) == 1:
                    continue
                selected[f'{n}_{i}_{name}'] = choose(z, vhat, matrices)
            # The minimizer of SURE among independent gains in [0,1]
            # gives the unstructured directional-shrinkage comparator.
            gain = np.maximum(0, 1-vhat[:, None]/np.maximum(z*z, 1e-30))
            selected[f'{n}_{i}_directional'] = gain.astype(np.float32)
    np.savez_compressed(OUT/'selector_choices.npz', **selected)


def average_se(values):
    return float(np.mean(values)), float(np.std(values, ddof=1)/np.sqrt(len(values)))


def true_risks(matrices, theta, v):
    bias = (matrices - np.eye(2)) @ theta
    return (bias*bias).sum(axis=1) + v*(matrices*matrices).sum(axis=(1, 2))


def compare_fixed_scores(candidates):
    """Check the unbiased two-law contrast and its one-sided error bound."""
    specs, gains = candidates['fixed_three']
    names = {0: 'independent', -1: 'opposed', 1: 'shared'}
    identity = np.eye(2)
    records = []
    for n in SIZES:
        v = NOISE_VARIANCE / n
        errors, vhat = observations(n)
        for u in FRACTIONS:
            theta = np.sqrt([1-u, u])
            z = theta + errors
            risks = true_risks(gains, theta, v)
            for a, b in ((1, 0), (2, 0), (2, 1)):
                first, second = gains[a], gains[b]
                H = (identity-first) @ (identity-first) - (identity-second) @ (identity-second)
                d = np.trace(first-second)
                delta = risks[a]-risks[b]
                obs = np.einsum('bi,ij,bj->b', z, H, z) + 2*d*vhat
                expectation = theta @ H @ theta + v*np.trace(H) + 2*v*d
                estimate_var = (2*v*v*np.sum(H*H) + 4*v*np.sum((H@theta)**2)
                                + 8*v*v*d*d/(n-2))
                np.testing.assert_allclose(expectation, delta, atol=1e-12)
                risk_error, se = average_se(obs-delta)
                records.append(dict(n=n, fraction_difference=u, first=names[int(specs[a,2])],
                    second=names[int(specs[b,2])], expected_contrast=delta,
                    empirical_contrast_error=risk_error, mc_se=se,
                    theoretical_contrast_variance=estimate_var,
                    empirical_contrast_variance=obs.var(ddof=1),
                    fraction_wrong_sign=np.mean(obs*delta < 0) if abs(delta)>1e-12 else None,
                    cantelli_error_bound=estimate_var/(estimate_var+delta*delta)))
    with (OUT/'selector_margin.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def evaluate(candidates):
    rows, pairs = [], []
    with np.load(OUT/'selector_choices.npz') as selected:
        for n in SIZES:
            errors, _ = observations(n)
            v = NOISE_VARIANCE/n
            for i, u in enumerate(FRACTIONS):
                theta = np.sqrt([1-u, u])
                z = theta + errors
                all_loss = {}
                for name in [*candidates, 'directional']:
                    p_winner = p_tied = p_shared = p_iid = p_opposed = None
                    if name == 'directional':
                        gain = selected[f'{n}_{i}_{name}'].astype(float)
                        fitted = gain*z
                        oracle_gain = theta**2/(theta**2 + v)
                        oracle_risk = ((1-oracle_gain)**2*theta**2 + v*oracle_gain**2).sum()
                        refit_risk = ((1-gain)**2*theta**2 + v*gain**2).sum(axis=1)
                    else:
                        specs, matrices = candidates[name]
                        ids = (selected[f'{n}_{i}_{name}'] if len(matrices) > 1
                               else np.zeros(REPLICATES, dtype=int))
                        risks = true_risks(matrices, theta, v)
                        oracle_risk = risks.min()
                        fitted = np.einsum('bij,bj->bi', matrices[ids], z)
                        refit_risk = risks[ids]
                        p_winner = float(np.mean(risks[ids] <= oracle_risk + 1e-10))
                        p_tied = int(np.sum(risks <= oracle_risk + 1e-10))
                        k = specs[ids, 2]
                        p_shared, p_iid, p_opposed = (float(np.mean(t)) for t in (k>0, k==0, k<0))
                    loss = ((fitted-theta)**2).sum(axis=1)
                    all_loss[name] = loss
                    risk, se = average_se(loss)
                    rows.append(dict(n=n, fraction_difference=u, method=name,
                        mean_clean_excess=risk, mc_se=se, oracle_clean_excess=float(oracle_risk),
                        risk_minus_best_fixed=float(risk-oracle_risk),
                        expected_fresh_fit_selection_regret=float(np.mean(refit_risk)-oracle_risk),
                        prob_chose_oracle=p_winner, number_of_tied_oracles=p_tied,
                        prob_positive=p_shared, prob_independent=p_iid, prob_negative=p_opposed))
                for a,b in [('fixed_three', 'fixed_iid'), ('joint','uniform'),
                            ('joint','unequal_iid'), ('joint','directional'),
                            ('joint','no_dropout'), ('uniform','no_dropout'),
                            ('fixed_shared','fixed_opposed')]:
                    delta, se = average_se(all_loss[a]-all_loss[b])
                    pairs.append(dict(n=n, fraction_difference=u, method=a, comparator=b,
                        mean_paired_difference=delta, mc_se=se, low=delta-1.96*se, high=delta+1.96*se))
    for fname, values in [('selector_results.csv', rows), ('selector_differences.csv', pairs)]:
        with (OUT/fname).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=values[0].keys())
            writer.writeheader()
            writer.writerows(values)


def check(candidates):
    # Direct sample from raw X,y and solve the p=2 masked linear normal equations.
    rg = np.random.default_rng(78109)
    n = 40
    Q = np.linalg.qr(rg.standard_normal((n, n)))[0]
    x = (Q[:, :2] * np.sqrt(n*G)) @ U.T
    gram = x.T@x/n
    np.testing.assert_allclose(gram, [[1,R],[R,1]], atol=1e-12)
    true_theta = np.sqrt([.75,.25])
    beta_raw = U @ (true_theta/np.sqrt(G))
    y = x@beta_raw + rg.normal(0, np.sqrt(NOISE_VARIANCE), n)
    z = Q[:, :2].T @ y / np.sqrt(n)
    sigma2_est = np.linalg.norm(y - Q[:, :2] @ (Q[:, :2].T @ y))**2 / (n-2)
    vhat = sigma2_est/n
    for name, (specs, mats) in candidates.items():
        for j in np.unique([0, len(mats)//2, len(mats)-1]):
            a, b, k = specs[j]
            raw_penalty = [[a, k*R], [k*R, b]]
            beta = np.linalg.solve(gram+raw_penalty, x.T@y/n)
            estimate = np.sqrt(G)*(U.T@beta)
            np.testing.assert_allclose(estimate, mats[j] @ z, atol=1e-10)
        if len(mats)>1:
            direct = ((mats@z-z)**2).sum(1) + 2*vhat*np.trace(mats, axis1=1, axis2=2)
            idx = choose(z[None, :], np.array([vhat]), mats)[0]
            np.testing.assert_allclose(direct[idx], direct.min(), atol=1e-12)
    for a,b,k in candidates['joint'][0]:
        q = 1/(1+a)
        p11 = (1+k)*q*q
        assert max(2*q-1, 0)-1e-12 <= p11 <= q+1e-12


def main():
    candidates = candidate_sets()
    check(candidates)
    select_all(candidates)
    lock = hashlib.sha256((OUT/'selector_choices.npz').read_bytes()).hexdigest()
    evaluate(candidates)
    compare_fixed_scores(candidates)
    protocol = dict(
        seed=SEED, signs_of_teacher=[1,1], n=SIZES, rho=R,
        difference_signal_fractions=FRACTIONS.tolist(), replicates=REPLICATES,
        signal_variance=1.0, noise_variance=NOISE_VARIANCE, bias_term='none',
        penalties=PENALTIES.tolist(),
        candidate_counts={name:len(specs) for name,(specs, _) in candidates.items()},
        joint_grid='For each penalty, six evenly spaced normalized covariances each from the minimum feasible value to zero and from zero to the maximum; zero is shared.',
        directional='Separate continuous gains in [0,1] for freely regularizing the sum and difference directions.',
        common_randomness='Same noise across all methods and fractions within n. Gaussian sequence observations are exact sufficient statistics for fixed design with Gaussian noise.',
        labels='Each fit uses precisely n labels, including n-2 residual contrasts estimating sigma squared; same labels choose hyperparameters and fit predictions. No external validation labels.',
        selector='SURE for each fixed candidate, using an independent residual variance estimate. The minimized SURE is not an unbiased risk estimate of the adaptive rule.',
        scoring='Squared error to the clean conditional mean integrated on test Gram = training Gram. Intervals are Monte Carlo uncertainty only. Fresh-fit selection regret prices a selected matrix on independent hypothetical training noise, analytically. Risk_minus_best_fixed scores the actual same-sample fitted coefficients.',
        frozen_choice_sha256=lock, direct_normal_equations_and_sure_verification=True)
    (OUT/'selector_protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
