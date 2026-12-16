"""Greedily choose a separate mask coupling for each pair using validation labels.

Compare greedy searches over positively correlated and random fixed pairs.
The keep rate is the independently tuned rate for each labeled sample size.
"""
import csv
import hashlib
import json

import numpy as np
from scipy.stats import t
from threadpoolctl import threadpool_limits

from small_sample_pairs import (HERE, OUT, SIZES, TUNE, dropout_penalty, fit, make_pairs,
                                risk, split_pool, stats, write_csv)


CHECKPOINTS = (0, 1, 3, 5, 15)


def select_path(training, validation, pairs, q, units):
    d = len(units)
    start = dropout_penalty(d, [], q, "iid")
    penalties = [start]
    details = []
    remaining = list(range(len(pairs)))

    def evaluate(penalty):
        return float(np.mean([risk(validation, fit(s, "dropout", penalty)) for s in training]))

    values = [evaluate(start)]
    for step in range(1, len(pairs)+1):
        best = None
        for k in remaining:
            i, j = pairs[k]
            for mode, p11 in (("shared", q), ("opposed", max(2*q-1, 0.))):
                variable = penalties[-1].copy()
                variable[i,j] = variable[j,i] = p11/q**2 - 1
                value = evaluate(variable)
                if best is None or value < best[0]:
                    best = (value, k, mode, variable)
        value, k, mode, variable = best
        if values[-1] - value <= 1e-12:
            break
        i,j = pairs[k]
        details.append(dict(step=step, first=int(units[i]), second=int(units[j]), mode=mode,
                            validation_loss=value, marginal_gain=values[-1]-value,
                            cumulative_gain=values[0]-value))
        penalties.append(variable)
        values.append(value)
        remaining.remove(k)
    return penalties, values, details


def main():
    with (OUT/"small_sample_choices.csv").open() as file:
        previous = list(csv.DictReader(file))
    with np.load(HERE/"data/mnist_features.npz") as data:
        raw = data["train_h"].astype(float)
        labels = data["train_y"]
        cal, val, pool = data["cal_idx"], data["val_idx"], data["head_pool_idx"]
    units = np.flatnonzero((raw[cal] > 0).mean(0) > .025)
    x, y = raw[:,units], np.eye(10)[labels]
    splits = {n:split_pool(labels, pool, n) for n in SIZES}
    with np.load(OUT/"small_sample_splits.npz") as saved:
        for n in SIZES:
            np.testing.assert_array_equal(saved[f"n{n}"], splits[n])
    groups, group_info = make_pairs(x[cal], units)
    validation = stats(x[val], y[val])
    params, choices, path_rows = {}, [], []
    for n, subsets in splits.items():
        training = [stats(x[idx], y[idx]) for idx in subsets[:TUNE]]
        chosen = {r["method"]:r for r in previous if int(r["n"]) == n}
        q = float(chosen["iid"]["q"])
        ridge_lambda = float(chosen["ridge"]["ridge_lambda"])
        params[n,"ridge"] = ("ridge", ridge_lambda)
        params[n,"iid"] = ("dropout", dropout_penalty(len(units), [], q, "iid"))
        for policy in ("ridge", "iid"):
            choices.append(dict(n=n, policy=policy, k=0, actual_changes=0, shared=0, opposed=0,
                                q=float(chosen[policy]["q"]), validation_loss=float(chosen[policy]["validation_loss"]),
                                validation_gain_iid=float(chosen["iid"]["validation_loss"])-float(chosen[policy]["validation_loss"])))
        for group, pairs in groups.items():
            penalties, values, details = select_path(training, validation, pairs, q, units)
            np.testing.assert_allclose(values[0], float(chosen["iid"]["validation_loss"]))
            path_rows.extend(dict(n=n, group=group, q=q, **r) for r in details)
            for k in CHECKPOINTS:
                step = min(k, len(details))
                name = f"{group}_k{k}"
                params[n,name] = ("dropout", penalties[step])
                shared = sum(r["mode"]=="shared" for r in details[:step])
                choices.append(dict(n=n, policy=name, k=k, actual_changes=step, shared=shared,
                                    opposed=step-shared, q=q, validation_loss=values[step],
                                    validation_gain_iid=values[0]-values[step]))

    write_csv("label_pair_choices.csv", choices)
    write_csv("label_pair_paths.csv", path_rows)
    lock = hashlib.sha256((OUT/"label_pair_paths.csv").read_bytes()).hexdigest()
    # Only now open the official test arrays for this exploratory comparison.
    with np.load(HERE/"data/mnist_features.npz") as data:
        xtest = data["test_h"][:,units].astype(float)
        test_labels = data["test_y"]
        test = stats(xtest, np.eye(10)[test_labels])
    results = []
    for n, subsets in splits.items():
        for fold, idx in enumerate(subsets[TUNE:]):
            sample = stats(x[idx], y[idx])
            for size, policy in params:
                if n != size:
                    continue
                w = fit(sample, *params[n,policy])
                train_loss = risk(sample,w)
                test_loss = risk(test,w)
                scores = xtest @ w[:-1] + w[-1]
                results.append(dict(n=n, fold=fold, policy=policy, test_loss=test_loss,
                                    train_loss=train_loss, gap=test_loss-train_loss,
                                    test_accuracy=float(np.mean(scores.argmax(1) == test_labels))))
    write_csv("label_pair_test.csv", results)
    summaries, contrasts = [], []
    for selected in choices:
        n, name = selected["n"], selected["policy"]
        rows = [r for r in results if r["n"]==n and r["policy"]==name]
        means = {metric:float(np.mean([r[metric] for r in rows]))
                 for metric in ("test_loss", "train_loss", "gap", "test_accuracy")}
        summaries.append(dict(**selected, **means))
        baselines = ["iid","ridge"]
        if name.startswith("coactive_"):
            baselines.append(name.replace("coactive_", "random_"))
        for baseline in baselines:
            if name==baseline:
                continue
            ref = [r for r in results if r["n"]==n and r["policy"]==baseline]
            for metric in ("test_loss", "train_loss", "gap", "test_accuracy"):
                diff = np.array([r[metric]-s[metric] for r,s in zip(rows,ref)])
                sem = np.std(diff,ddof=1)/np.sqrt(len(diff))
                h = t.ppf(.975,len(diff)-1)*sem
                contrasts.append(dict(n=n, policy=name, baseline=baseline, metric=metric,
                                      difference=float(diff.mean()), low=float(diff.mean()-h),
                                      high=float(diff.mean()+h), lower_count=int(np.sum(diff<0))))
    summary = dict(protocol="Post-hoc label-informed method. Keep q fixed to the iid choice separately at n=30,100,480. Each greedy step changes the mode of a previously independent pair to shared or opposed to minimize mean held-out validation loss across six tuning fits. Accept only mean gains over 1e-12; at most 15 changes. The same selected modes are applied to 20 further training sets per n with no additional search. The comparison at k=15 (all accepted) is primary. k=0,1,3,5 are fixed path diagnostics. The two matchings have equal search budgets. Previously examined official MNIST test set and one pretrained encoder. Descriptive unadjusted paired t intervals cover variation across evaluation fits on fixed test data.",
                   path_sha256=lock, positive_and_random_pairs=group_info, settings_and_means=summaries, contrasts=contrasts)
    (OUT/"label_pair_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    for n in SIZES:
        print(n,[(r["policy"],r["shared"],r["opposed"],round(r["validation_gain_iid"],7),
                  round(r["test_loss"],7)) for r in summaries
                 if r["n"]==n and r["policy"] in ("ridge","iid","coactive_k15","random_k15")])
        print([(r["baseline"],round(r["difference"],7),round(r["low"],7),round(r["high"],7))
               for r in contrasts if r["n"]==n and r["policy"]=="coactive_k15" and r["metric"]=="test_loss"])


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
