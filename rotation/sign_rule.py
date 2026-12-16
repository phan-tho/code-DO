"""Probability of choosing the better of two endpoint mask laws from noisy labels."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr


HERE = Path(__file__).resolve().parent
RHO = 0.8
SIGNAL = 1.0
NOISE_VARIANCE = 8.0
SEED = 90674
REPLICATES = 60_000


def label_estimates(n, rng):
    """Generate actual label noise on a fixed design with the specified Gram.

    In the whitened sum/difference coordinates, the columns below have Gram I.
    The returned noise is the error of least squares in these coordinates.
    """
    t = 2 * np.pi * np.arange(n) / n
    design = np.sqrt(2.0) * np.stack([np.cos(t), np.sin(t)], axis=1)
    np.testing.assert_allclose(design.T @ design / n, np.eye(2), atol=1e-14)
    out = np.empty((REPLICATES, 2))
    for start in range(0, REPLICATES, 2048):
        block = out[start:start + 2048]
        errors = rng.normal(scale=np.sqrt(NOISE_VARIANCE), size=(len(block), n))
        block[:] = errors @ design / n
    return out


def evaluate():
    plus, minus = 1 + RHO, 1 - RHO
    shrink_shared = np.array([0.5, 0.5])
    shrink_opposed = np.array([plus, minus]) / 2
    rng = np.random.default_rng(SEED)
    rows = []
    for n in (10, 20, 40, 160):
        v = NOISE_VARIANCE / n
        switch = 0.5 - RHO / 4 - RHO * v / (2 * SIGNAL)
        angle = np.arcsin(np.sqrt(np.clip(switch, 0, 1)))
        noise_select = label_estimates(n, rng)
        noise_refit = label_estimates(n, rng)
        # Additional points bracket the exact cutoff at matched angular distances.
        offsets = angle + np.deg2rad(np.array([-20, -10, -5, 0, 5, 10, 20]))
        u_grid = np.unique(np.r_[np.linspace(0, 1, 101), np.sin(offsets[(offsets >= 0) &
                                                                        (offsets <= np.pi/2)])**2])
        for u in u_grid:
            theta = np.arcsin(np.sqrt(u))
            energy = SIGNAL * np.array([1 - u, u])
            target = np.sqrt(energy)
            estimate = target + noise_select
            if switch <= 0 or switch >= 1:
                choose = np.full(REPLICATES, switch <= 0)
                prob_shared = float(switch <= 0)
            else:
                evidence = np.cos(angle)*estimate[:, 1] - np.sin(angle)*estimate[:, 0]
                choose = evidence >= 0
                prob_shared = ndtr(np.sqrt(SIGNAL/v)*np.sin(theta - angle))
            shared_risk = np.sum((1-shrink_shared)**2 * energy + v * shrink_shared**2)
            opposed_risk = np.sum((1-shrink_opposed)**2 * energy + v * shrink_opposed**2)
            np.testing.assert_allclose(opposed_risk - shared_risk, SIGNAL*RHO*(u-switch),
                                       atol=1e-14)
            # Independent noisy labels for fitting allow a direct test of the
            # risk of deploying the law chosen on a pilot dataset.
            refit = target + noise_refit
            shared_loss = np.sum((refit * shrink_shared - target)**2, axis=1)
            opposed_loss = np.sum((refit * shrink_opposed - target)**2, axis=1)
            loss = np.where(choose, shared_loss, opposed_loss)
            risk = prob_shared*shared_risk + (1-prob_shared)*opposed_risk
            rows.append(dict(n=n, u=float(u), theta_deg=float(np.rad2deg(theta)),
                             switch=float(switch), p_shared_theory=float(prob_shared),
                             p_shared_empirical=float(choose.mean()),
                             share_probability_se=float(np.sqrt(prob_shared*(1-prob_shared)/REPLICATES)),
                             shared_risk=float(shared_risk), opposed_risk=float(opposed_risk),
                             selected_risk_theory=float(risk), selected_risk_empirical=float(loss.mean()),
                             selected_risk_se=float(loss.std(ddof=1)/np.sqrt(REPLICATES)),
                             expected_regret=float(risk-min(shared_risk,opposed_risk))))
    with (HERE / "sign_rule.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "replicates": REPLICATES, "seed": SEED, "noise_variance": NOISE_VARIANCE,
        "rho": RHO, "signal_variance": SIGNAL,
        "scope": "Two endpoint masks at q=0.5. Sign recovery uses n labeled examples, "
                 "known signal norm, noise and design, and a nonnegative teacher in the "
                 "specified sum/difference basis. Predictive-risk evaluation uses a second, "
                 "independent n-example refit. Simulated curves share noise across u.",
        "max_probability_error": max(abs(r["p_shared_theory"]-r["p_shared_empirical"]) for r in rows),
        "max_risk_error": max(abs(r["selected_risk_theory"]-r["selected_risk_empirical"]) for r in rows),
        "near_switch": []
    }
    for n in (20, 40, 160):
        cutoff = next(r["switch"] for r in rows if r["n"] == n)
        angle = np.arcsin(np.sqrt(cutoff))
        for delta in (5, 10, 20):
            d = np.deg2rad(delta)
            if angle < d:
                continue
            lo, hi = [min((r for r in rows if r["n"] == n),
                          key=lambda r: abs(r["theta_deg"]-np.rad2deg(t)))
                      for t in (angle-d, angle+d)]
            empirical = (1-lo["p_shared_empirical"] + hi["p_shared_empirical"])/2
            summary["near_switch"].append(dict(n=n, half_separation_degrees=delta,
                        optimal_accuracy=float(ndtr(np.sqrt(SIGNAL*n/NOISE_VARIANCE)*np.sin(d))),
                        empirical_accuracy=float(empirical)))
    (HERE / "sign_rule_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    evaluate()
