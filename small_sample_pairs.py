"""Small-n exact fits of mask-averaged squared error for disjoint feature pairs.

An unmasked intercept is fitted freely. For inverted mask covariance D, dropout
adds (H.T H / n) * D to the centered normal matrix, with * elementwise. The
clean predictions from this exact solution contain no optimization noise.
"""
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import t
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
SIZES = (30, 100, 480)
TUNE, EVALUATE = 6, 20
SEED = 187203
KEEPS = (1., .999, .995, .99, .98, .97, .95, .925, .9, .85, .8, .75, .65, .5, .35, .2)
METHODS = ("dense", "ridge", "iid", "coactive", "random")


def make_pairs(h, units):
    corr = np.corrcoef(h, rowvar=False)
    ordered = sorted(itertools.combinations(range(h.shape[1]), 2),
                     key=lambda ij: -corr[ij])
    used = set()
    coactive = []
    for i, j in ordered:
        if i not in used and j not in used and corr[i, j] > 0:
            coactive.append((i, j))
            used.update((i, j))
    perm = np.random.default_rng(SEED).permutation(h.shape[1])
    random = [tuple(k) for k in perm[:2*len(coactive)].reshape(-1, 2)]
    masks = {"coactive": coactive, "random": random}
    names = {method: [(int(units[i]), int(units[j]), float(corr[i, j])) for i,j in group]
             for method, group in masks.items()}
    return masks, names


def dropout_penalty(d, pairs, q, sign):
    penalty = np.eye(d) * (1/q - 1)
    if sign == "iid":
        return penalty
    p11 = q if sign == "shared" else max(2*q-1, 0.)
    i, j = np.asarray(pairs).T
    penalty[i, j] = penalty[j, i] = p11/q**2 - 1.
    return penalty


def check_normal_equations():
    # Weighted enumeration for a non-half keep rate with an unmasked intercept.
    x = np.array([[.2, 1.], [1.4, .8], [2., .3]])
    y = np.array([[1.], [.4], [0.]])
    q = .8
    for sign, p11 in (("iid", q*q), ("shared", q), ("opposed", 2*q-1)):
        joint = np.array([[1-2*q+p11, q-p11], [q-p11, p11]])
        lhs = np.zeros((3,3))
        rhs = np.zeros((3,1))
        for b in itertools.product((0,1), repeat=2):
            X = np.column_stack([x * np.array(b) / q, np.ones(len(x))])
            lhs += joint[b] * X.T @ X / len(x)
            rhs += joint[b] * X.T @ y / len(x)
        formula = fit(stats(x,y), "dropout", dropout_penalty(2, [(0,1)], q, sign))
        np.testing.assert_allclose(formula, np.linalg.solve(lhs,rhs), atol=1e-12)


def split_pool(y, pool, n):
    rng = np.random.default_rng(SEED + n)
    per_class = n // 10
    draws = [rng.permutation(pool[y[pool] == j])[:(TUNE + EVALUATE)*per_class]
             .reshape(TUNE + EVALUATE, per_class) for j in range(10)]
    subsets = np.concatenate(draws, axis=1)
    assert len(np.unique(subsets)) == subsets.size
    return subsets


def stats(x, y):
    d = x.shape[1]
    design = np.column_stack((x, np.ones(len(x))))
    gram = design.T @ design / len(x)
    target = design.T @ y / len(x)
    norm = np.sum(y*y) / len(x)
    centered = (x-x.mean(0)).T @ (x-x.mean(0)) / len(x)
    cross = (x-x.mean(0)).T @ (y-y.mean(0)) / len(x)
    return dict(gram=gram, target=target, norm=norm, centered=centered, cross=cross,
                mean_x=gram[d,:d], mean_y=target[d])


def fit(s, kind, penalty):
    G = s["centered"]
    d = G.shape[0]
    normal = G + (np.eye(d)*penalty if kind == "ridge" else s["gram"][:d,:d]*penalty)
    # Use one consistent minimum-norm solution for singular and dense cases.
    w = np.linalg.pinv(normal, rcond=1e-12, hermitian=True) @ s["cross"]
    return np.vstack([w, s["mean_y"] - s["mean_x"] @ w])


def risk(s, w):
    return float(s["norm"] - 2*np.sum(s["target"]*w) + np.sum(w * (s["gram"] @ w)))


def candidates(d, pairings):
    # Key tuples store an equivalent keep-rate for ridge, penalty=(1-q)/q.
    result = {}
    for q in KEEPS:
        result["ridge", "scalar", q] = ("ridge", 1/q-1)
        result["iid", "iid", q] = ("dropout", dropout_penalty(d, [], q, "iid"))
        if q < 1:
            for group, pairs in pairings.items():
                for sign in ("shared", "opposed"):
                    result[group, sign, q] = ("dropout", dropout_penalty(d, pairs, q, sign))
    return result


def eligible(key, method):
    if method == "dense":
        return key == ("iid", "iid", 1.)
    if method in ("ridge","iid"):
        return key[0] == method
    return key[0] in ("iid", method)


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    check_normal_equations()
    with np.load(HERE/"data/mnist_features.npz") as data:
        raw = data["train_h"].astype(float)
        labels = data["train_y"]
        cal = data["cal_idx"]
        val = data["val_idx"]
        pool = data["head_pool_idx"]
    units = np.flatnonzero((raw[cal] > 0).mean(0) > .025)
    x = raw[:,units]
    y = np.eye(10)[labels]
    groups, group_info = make_pairs(x[cal], units)
    available = candidates(x.shape[1], groups)
    splits = {n: split_pool(labels, pool, n) for n in SIZES}
    np.savez_compressed(OUT/"small_sample_splits.npz", **{f"n{n}":v for n,v in splits.items()})
    validation = stats(x[val], y[val])
    choices, tuning, book = [], [], {}
    for n, subsets in splits.items():
        training = [stats(x[idx], y[idx]) for idx in subsets[:TUNE]]
        scores = {}
        for key, (kind, penalty) in available.items():
            scores[key] = float(np.mean([risk(validation, fit(s, kind, penalty)) for s in training]))
            tuning.append(dict(n=n, group=key[0], coupling=key[1], q=key[2], val_loss=scores[key]))
        for method in METHODS:
            key = min((k for k in scores if eligible(k, method)), key=scores.get)
            book[n,method] = key
            choices.append(dict(n=n, method=method, selected_group=key[0], selected_coupling=key[1],
                                q=key[2], ridge_lambda=1/key[2]-1 if key[0]=="ridge" else "",
                                validation_loss=scores[key]))
    write_csv("small_sample_tuning.csv", tuning)
    write_csv("small_sample_choices.csv", choices)
    # The selector for each size is now written. All evaluation subsets use the same setting.
    with np.load(HERE/"data/mnist_features.npz") as data:
        xtest = data["test_h"][:, units].astype(float)
        ytest = np.eye(10)[data["test_y"]]
    test = stats(xtest, ytest)
    results, comparisons, means = [], [], []
    for n, subsets in splits.items():
        for fold, idx in enumerate(subsets[TUNE:]):
            s = stats(x[idx], y[idx])
            for method in METHODS:
                key = book[n,method]
                w = fit(s, *available[key])
                train_loss, test_loss = risk(s, w), risk(test, w)
                acc = np.mean((xtest @ w[:-1] + w[-1]).argmax(1) == ytest.argmax(1))
                results.append(dict(n=n, fold=fold, method=method, group=key[0], coupling=key[1],
                                    q=key[2], test_loss=test_loss, train_loss=train_loss,
                                    gap=test_loss-train_loss, test_accuracy=float(acc)))
        for method in METHODS:
            rows = [r for r in results if r["method"] == method and r["n"] == n]
            means.append(dict(n=n, method=method, **{
                k:float(np.mean([r[k] for r in rows])) for k in ("test_loss","train_loss","gap","test_accuracy")},
                median_test_loss=float(np.median([r["test_loss"] for r in rows]))))
            if method == "coactive":
                continue
            alt = [r for r in results if r["method"] == "coactive" and r["n"] == n]
            for metric in ("test_loss", "train_loss", "gap", "test_accuracy"):
                diff = np.array([a[metric]-b[metric] for a,b in zip(alt, rows)])
                h = t.ppf(.975, len(diff)-1) * np.std(diff,ddof=1)/np.sqrt(len(diff))
                comparisons.append(dict(n=n, method="coactive", baseline=method, metric=metric,
                                        difference=float(diff.mean()), low=float(diff.mean()-h),
                                        high=float(diff.mean()+h), coactive_lower_count=int((diff < 0).sum())))
    write_csv("small_sample_test.csv", results)
    res = dict(protocol="Post-hoc exploratory follow-up using the previously explored test set and one 35k pretrained encoder. Each n uses 6 balanced tuning fits, each scored on 5,000 shared validation images, and 20 further balanced head-training sets, disjoint within n. Exact unmasked-intercept square-loss minimizer. Heads share the 10k official test images. Signed gap is clean test minus clean training loss. Unadjusted paired t intervals reflect only training-subset variation; subsets are sampled without replacement. Features use the stored pretraining RMS scaling and exclude calibration positive rate <=2.5%. Exclusive pairs use minimal P(1,1) for q, shared pairs maximal. Leftover features receive independent masks. Random and coactive sets use the same number of pairs and same hyperparameter grid. Positive pairing uses a greedy descending positive Pearson correlation on calibration features. Ordinary ridge excludes the intercept and uses the same grid in penalty=(1-q)/q units.",
               n_tune=TUNE, n_eval=EVALUATE, units=units.tolist(), pairs=group_info, keep_grid=KEEPS,
               mask_normal_equation_enumeration_pass=True, choices=choices, means=means, contrasts=comparisons)
    (OUT/"small_sample_summary.json").write_text(json.dumps(res, indent=2)+"\n")
    for n in SIZES:
        print(n, [(r["method"], r["selected_coupling"], r["q"]) for r in choices if r["n"] == n])
        print([(r["method"],round(r["test_loss"],6)) for r in means if r["n"] == n])
        print([(r["baseline"],round(r["difference"],6),round(r["low"],6),round(r["high"],6))
               for r in comparisons if r["n"] == n and r["metric"] == "test_loss"])


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
