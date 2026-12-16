"""A held-out, one-step mask comparison on all quartets of 32 trained MNIST units."""
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
LAMBDA = 0.1
RATE = 0.01
BATCH = 8
N = 512
SEEDS = (101, 202, 303, 404)
CANDIDATES = np.array(list(itertools.combinations(range(32), 4)))
PAIRS = np.array(list(itertools.combinations(range(32), 2)))
PAIR_ID = {tuple(pair): i for i, pair in enumerate(PAIRS)}


def cross_product(h):
    return h.T @ h / len(h)


def quartet_moments(h):
    """Each coactivation is one entry of the Gram matrix of pair-products."""
    pair_values = h[:, PAIRS[:, 0]] * h[:, PAIRS[:, 1]]
    gram = cross_product(pair_values)
    left = [PAIR_ID[tuple(q[:2])] for q in CANDIDATES]
    right = [PAIR_ID[tuple(q[2:])] for q in CANDIDATES]
    return gram[left, right]


def geometry(c, ww):
    # Coefficient of the all-four-distinct mask product in squared prediction risk.
    coeff = np.zeros(len(CANDIDATES))
    for i, j in itertools.combinations(range(4), 2):
        k, l = [a for a in range(4) if a not in (i, j)]
        coeff += ww[CANDIDATES[:, i], CANDIDATES[:, j]] * c[CANDIDATES[:, k], CANDIDATES[:, l]]
    return coeff


def grouping(order):
    used = set()
    group = []
    for index in order:
        q = CANDIDATES[index]
        if used.isdisjoint(q):
            group.append(index)
            used.update(q)
            if len(group) == 8:
                break
    return np.array(group)


def empirical_check():
    """Enumerate every mask and evaluate literal dense test predictions in a small network."""
    rng = np.random.default_rng(918)
    w = rng.normal(size=(5, 3))
    x = rng.normal(size=5)
    y = rng.normal(size=3)
    held_x = rng.normal(size=(23, 5))
    held_y = rng.normal(size=(23, 3))
    values = [[], []]
    for mask in itertools.product((0, 1), repeat=5):
        z = x * 2 * np.array(mask)
        updated = w - RATE * np.outer(z, z @ w - y)
        mse = np.square(held_x @ updated - held_y).sum(1).mean()
        values[sum(mask[:4]) % 2].append(mse)
    enumeration = np.mean(values[0]) - np.mean(values[1])
    c = cross_product(held_x)
    coef = 0.0
    for i, j in itertools.combinations(range(4), 2):
        k, l = [a for a in range(4) if a not in (i, j)]
        coef += (w[i] @ w[j]) * c[k, l]
    formula = 8 * RATE**2 * np.prod(x[:4]) * coef
    np.testing.assert_allclose(formula, enumeration, rtol=1e-8, atol=1e-13)
    return {"direct_prediction_loss_difference": enumeration, "formula": formula}


def main():
    OUT.mkdir(exist_ok=True)
    checks = empirical_check()
    with np.load(ROOT / "data" / "mnist_features.npz") as data:
        h = data["train_h"].astype(float)
        y = np.eye(10)[data["train_y"]]
        pool = data["head_pool_idx"]
        calibration = data["cal_idx"]
        cc = cross_product(h[calibration])
        rng = np.random.default_rng(17081)
        parts = rng.permutation(pool)[:N*len(SEEDS)].reshape(len(SEEDS), N)
        pending = []
        pred_rows = []
        for seed, ids in zip(SEEDS, parts):
            hx = h[ids]
            x = np.column_stack((hx, np.ones(N)))
            penalty = np.diag(np.r_[LAMBDA * np.mean(hx**2, axis=0), 0.])
            # A unit can be identically zero on a small head split. Use the minimum-norm solution.
            w = np.linalg.lstsq(cross_product(x) + penalty, x.T @ y[ids] / N, rcond=1e-12)[0]
            ww = w[:-1] @ w[:-1].T
            product = quartet_moments(hx)
            # Expected even minus odd summed square error for one update.
            pred = (8 * RATE**2 / BATCH) * product * geometry(cc, ww)
            random_blocks = grouping(np.random.default_rng(seed).permutation(len(pred)))
            scores = grouping(np.argsort(-np.abs(pred)))
            pending.append((seed, w, ww, product, pred, scores, random_blocks, ids))
            pred_rows.append(pred)
        np.savez_compressed(OUT / "terminal_predictions.npz", quartets=CANDIDATES,
                            predicted=np.stack(pred_rows), head_rows=parts,
                            selected=np.stack([p[5] for p in pending]))
        # Open official test arrays only after grouping and prediction.
        ht = data["test_h"].astype(float)
        yt = np.eye(10)[data["test_y"]]
    ct = cross_product(ht)
    x_test = np.column_stack((ht, np.ones(len(ht))))
    rows, case_results = [], []
    for seed, w, ww, product, pred, scores, random_blocks, ids in pending:
        observed = (8 * RATE**2 / BATCH) * product * geometry(ct, ww)
        substantial = np.abs(observed) > 1e-12
        train_c = cross_product(h[ids])
        train_diff = (8 * RATE**2 / BATCH) * product * geometry(train_c, ww)
        # Difference between independent and the tested policy using its selected parity sign.
        gain = .5 * np.sign(pred) * observed
        gap_gain = .5 * np.sign(pred) * (observed - train_diff)
        label_mse = np.square(x_test @ w - yt).sum(1).mean()
        case_results.append({
            "head_seed_for_random_group": seed, "initial_test_sse": label_mse,
            "quartets_above_tie_floor": int(substantial.sum()),
            "sign_accuracy_above_tie_floor": np.mean(np.sign(observed[substantial]) == np.sign(pred[substantial])),
            "spearman_predicted_observed": spearmanr(pred, observed).statistic,
            "max_abs_effect": float(np.max(np.abs(observed))),
            "median_abs_effect": np.median(np.abs(observed)),
            "selected_blocks_iid_minus_policy": gain[scores].sum(),
            "random_blocks_iid_minus_policy": gain[random_blocks].sum(),
            "selected_blocks_signed_gap_reduction": gap_gain[scores].sum(),
            "selected_positive_even_minus_odd": int((observed[scores] > 0).sum()),
            "most_influential": CANDIDATES[scores[0]].tolist()
        })
        for idx in np.argsort(-np.abs(pred))[:100]:
            rows.append([seed, *CANDIDATES[idx], pred[idx], observed[idx], train_diff[idx], int(idx in scores)])
    with (OUT / "terminal_top_quartets.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "i", "j", "k", "l", "cal_pred_even_minus_odd",
                         "test_even_minus_odd", "train_even_minus_odd", "selected_in_partition"])
        writer.writerows(rows)
    result = {
        "scope": "Fixed fitted ridge warm start; one terminal minibatch SGD update; exact held-out expected effect of a counterfactual mask law, not retraining.",
        "outcome": "Sum of squared residuals on 10 raw one-hot scores, averaged per image. Smaller is better.",
        "protocol": {"head_n": N, "disjoint_head_sets":len(parts), "ridge_lambda": LAMBDA,
                     "lr": RATE, "batch": BATCH, "retain":0.5, "cal_n":len(calibration),
                     "test_n":len(ht), "quartets":len(CANDIDATES), "tie_floor":1e-12},
        "literal_enumeration_validation":checks,"cases":case_results,
    }
    print(json.dumps(result, indent=2))
    (OUT / "terminal_geometry.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
