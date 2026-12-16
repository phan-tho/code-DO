"""Check a sufficient continuum-wide abstention condition after same-label rate tuning."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import f
from threadpoolctl import threadpool_limits

import experiment as pilot
from tuned_reference import RATES, SUBSPACES


HERE = Path(__file__).resolve().parent


def plane_geometry(G, C):
    eigenvalues, vectors = np.linalg.eigh(G)
    root = (vectors * np.sqrt(eigenvalues)) @ vectors.T
    inverse_root = (vectors / np.sqrt(eigenvalues)) @ vectors.T
    T = inverse_root @ C @ inverse_root
    planes = {}
    sure_bounds = {}
    for q in RATES[RATES < 1]:
        system = G + (1 / q - 1) * np.diag(np.diag(G))
        A = root @ np.linalg.solve(system, root)
        lost_df = np.trace(T @ (np.eye(len(G)) - A))
        planes[q] = []
        bounds = []
        for pair in pilot.PAIRS:
            update = np.linalg.solve(system, np.eye(len(G))[:, pair])
            plane, _ = np.linalg.qr(inverse_root @ C @ update)
            planes[q].append(plane)
            inverse_metric = plane.T @ np.linalg.solve(T, plane)
            bounds.append(2 * np.linalg.eigvalsh(inverse_metric)[-1] * lost_df)
        sure_bounds[q] = np.sqrt(max(bounds))
    return root, planes, sure_bounds


def summarize(n, beta, noise, sd, Ginv, C, rates, root, planes, sure_bounds):
    z = beta + noise
    fits = z @ rates.transpose(0, 2, 1)
    residual = fits - z
    trace = np.einsum("ij,kjl,li->k", C, rates, Ginv)
    sure = np.sum((residual @ C)*residual, axis=-1) + 2*sd**2/n * trace[:, None]
    chosen = np.argmin(sure, axis=0)
    max_score = np.zeros(len(z))
    sure_cap = np.zeros(len(z))
    for k, q in enumerate(RATES[RATES < 1]):
        selected = chosen == k
        rebound = (z[selected]-fits[k, selected]) @ root
        projected = [np.linalg.norm(rebound @ basis, axis=1) for basis in planes[q]]
        max_score[selected] = np.max(projected, axis=0) * np.sqrt(n) / sd[selected]
        sure_cap[selected] = sure_bounds[q]
    # Since OLS was selectable, adjusted SURE cannot exceed its OLS value.
    np.testing.assert_array_less(max_score, sure_cap + 1e-10)
    adjusted = np.sqrt(2*f.ppf(1-pilot.DELTA/SUBSPACES, 2, n-pilot.P))
    single = np.sqrt(2*f.ppf(1-pilot.DELTA, 2, n-pilot.P))
    return dict(replicates=len(z), q_one_count=int(np.sum(RATES[chosen] == 1)),
                adjusted_critical=float(adjusted), single_critical=float(single),
                all_planes_blocked_adjusted=int(np.sum(max_score <= adjusted)),
                all_planes_blocked_single=int(np.sum(max_score <= single)),
                blocked_by_rate_only_bound=int(np.sum(sure_cap <= adjusted)),
                plane_max_score_median=float(np.median(max_score)),
                plane_max_score_p95=float(np.quantile(max_score, .95)),
                plane_max_score_max=float(np.max(max_score)),
                tuned_iid_mean_risk=float(np.mean(np.einsum(
                    "bi,ij,bj->b", fits[chosen,np.arange(len(z))]-beta, C,
                    fits[chosen,np.arange(len(z))]-beta))))


def main():
    G, C = pilot.moments()
    Ginv = np.linalg.inv(G)
    _, candidates, rates, _ = pilot.candidates(G)
    root, planes, sure_bounds = plane_geometry(G, C)
    with (HERE / "tuned_reference.csv").open() as file:
        previous = {(int(r["n"]), r["scenario"]):r for r in csv.DictReader(file)}
    results = []
    for n in pilot.SIZES:
        rng = np.random.default_rng(pilot.SEED+n)
        noise = rng.normal(size=(pilot.DRAWS, pilot.P)) @ np.linalg.cholesky(Ginv).T
        noise *= np.sqrt(pilot.SIGMA2/n)
        sd = np.sqrt(pilot.SIGMA2*rng.chisquare(n-pilot.P,size=pilot.DRAWS)/(n-pilot.P))
        for name, _, beta in pilot.policies(n, G, Ginv, C, candidates):
            stats = summarize(n, beta, noise, sd, Ginv, C, rates, root, planes, sure_bounds)
            prior = previous[n, name]
            np.testing.assert_allclose(stats["tuned_iid_mean_risk"],
                                       float(prior["tuned_iid_risk"]), atol=1e-12, rtol=0)
            assert stats["q_one_count"] == round(pilot.DRAWS * float(prior["fraction_q_1"]))
            results.append(dict(n=n, scenario=name, **stats))
    summary = dict(
        scope="Deterministic sufficient condition for abstention by this specific "
              "ellipsoidal upper-confidence-bound rule, after selecting a keep rate "
              "by same-sample SURE. Includes the whole feasible single-pair path.",
        score="For each pair plane W=range(G^(-1/2) C (G+Pq)^(-1) E_pair), project "
              "G^(1/2)(OLS - b0) onto W and scale its norm by sqrt(n)/s. "
              "The maximum over the six pairs is recorded for each fit.",
        adjusted="All pair changes have nonnegative upper confidence bounds if the "
                 "maximum score does not exceed sqrt(2 F_{2,n-p}(1-alpha/36)).",
        single="Diagnostic comparison using the threshold for a predeclared single "
               "plane. This does not grant simultaneous coverage after selecting the rate and pair.",
        sure_only_bound="max over eligible W of sqrt(2 ||Q_W^T T^(-1) Q_W||op "
                        "tr[T(I-Aq)]), T=G^(-1/2) C G^(-1/2), "
                        "Aq=G^(1/2)(G+Pq)^(-1)G^(1/2), Q_W orthonormal. "
                        "Uses SURE(q) <= SURE(OLS); needs the chosen rate but not the fitted coefficients.",
        q_one="A selected keep rate of one trivially prevents a coupling change and "
              "contributes zero to the scores and their deterministic upper bound.",
        seed=pilot.SEED, confidence=1-pilot.DELTA, subspaces=SUBSPACES, cells=results)
    (HERE/"no_switch_diagnostic.json").write_text(json.dumps(summary, indent=2)+"\n")
    for cell in results:
        print(cell["n"], cell["scenario"], cell["all_planes_blocked_adjusted"],
              cell["all_planes_blocked_single"], cell["blocked_by_rate_only_bound"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
