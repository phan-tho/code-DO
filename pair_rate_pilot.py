"""Tune the keep rate, pair dependence and SGD step on one separate head fit.

For each original quartet, the first head-training subset and the validation labels
choose the settings. The other eight head-training subsets evaluate the locked
choices at T=100. All reported risks integrate the minibatch and mask draws.
"""
import csv
import itertools
import json
from collections import Counter

import numpy as np
from threadpoolctl import threadpool_limits

from quartet_pilot import (BITS, HERE, MOMENTS, OUT, RATES, digest, fit_moments, folds,
                           risk, save_rows, sufficient, trajectory)


HORIZON = 100
KEEPS = (0.5, 0.8, 0.95, 1.0)
COUPLINGS = ("independent", "shared", "opposed")


def pair_mask_moments(pair, q, coupling):
    # A joint Bernoulli law with equal marginal q is specified by P(1,1).
    both = {"independent": q*q, "shared": q, "opposed": max(0.0, 2*q-1)}[coupling]
    pair_prob = np.array([[1-2*q+both, q-both], [q-both, both]])
    rest = [i for i in range(4) if i not in pair]
    weights = pair_prob[BITS[:, pair[0]].astype(int), BITS[:, pair[1]].astype(int)]
    for i in rest:
        weights = weights * np.where(BITS[:, i] > 0, q, 1-q)
    np.testing.assert_allclose(weights.sum(), 1)
    if weights.min() < -1e-14:
        raise ValueError("Negative mask mass")
    masks = BITS / q
    result = []
    for indices in ("i", "ij", "ijk", "ijkl"):
        einsum = "m," + ",".join("m" + letter for letter in indices) + "->" + indices
        result.append(np.einsum(einsum, weights, *([masks] * len(indices))))
    np.testing.assert_allclose(result[0], np.ones(4))
    np.testing.assert_allclose(result[1][pair], both/q**2)
    return result


def register_laws(pair):
    candidates = []
    for q in KEEPS:
        for coupling in COUPLINGS if q < 1 else ("independent",):
            law = f"{coupling}_{q:g}"
            MOMENTS[law] = pair_mask_moments(pair, q, coupling)
            if coupling == "independent" and q in (0.5, 0.8, 1.0):
                reference = {0.5: "iid50", 0.8: "iid80", 1.0: "dense"}[q]
                for moment, check in zip(MOMENTS[law], MOMENTS[reference]):
                    np.testing.assert_allclose(moment, check)
            candidates.append((q, coupling, law))
    return candidates


def choose_policies(rows):
    pools = {"tuned_iid": [r for r in rows if r["coupling"] == "independent"],
             "tuned_pair_allowed": rows}
    for q in KEEPS:
        at_q = [r for r in rows if r["keep"] == q]
        pools[f"iid_at_{q:g}"] = [r for r in at_q if r["coupling"] == "independent"]
        pools[f"pair_allowed_at_{q:g}"] = at_q
        if q < 1:
            pools[f"always_shared_at_{q:g}"] = [r for r in at_q if r["coupling"] == "shared"]
    return {policy: min(candidates, key=lambda r: r["validation_loss"])
            for policy, candidates in pools.items()}


def main():
    with (OUT / "quartet_groups.csv").open() as file:
        groups = list(csv.DictReader(file))
    path = HERE / "data" / "mnist_features.npz"
    with np.load(path) as data:
        features = data["train_h"].astype(float)
        labels = data["train_y"]
        calibration = data["cal_idx"]
        validation = data["val_idx"]
        tuning_set, *evaluation_sets = folds(labels, data["head_pool_idx"])

    tune_rows, choices, plans = [], [], []
    for group in groups:
        units = list(map(int, group["units"].split(",")))
        x = features[:, units]
        pairs = list(itertools.combinations(range(4), 2))
        pair = max(pairs, key=lambda p: np.all(x[calibration][:, p] > 0, axis=1).mean())
        train_stats = fit_moments(x[tuning_set], labels[tuning_set])
        val_stats = sufficient(x[validation], labels[validation])
        rows = []
        for q, coupling, law in register_laws(pair):
            for step in RATES:
                fitted = trajectory(train_stats, law, step, (HORIZON,))[HORIZON]
                with np.errstate(over="ignore", invalid="ignore"):
                    loss = risk(val_stats, fitted)
                rows.append(dict(quartet_id=int(group["quartet_id"]), keep=q,
                                 coupling=coupling, law=law, eta=step,
                                 validation_loss=float(loss) if np.isfinite(loss) else float("inf")))
        selected = choose_policies(rows)
        # On nonnegative features, the pair term in the mask-averaged square loss
        # for a *fixed* readout has the sign of the rows' inner product. Test this
        # simple heuristic at the independent tuning fit, keeping the comparison
        # with always sharing under the same per-law learning-rate selection.
        for q in (p for p in KEEPS if p < 1):
            iid = selected[f"iid_at_{q:g}"]
            w, _ = trajectory(train_stats, iid["law"], iid["eta"], (HORIZON,))[HORIZON]
            predicted_coupling = "shared" if w[pair[0]] @ w[pair[1]] < 0 else "opposed"
            same = [r for r in rows if r["keep"] == q and r["coupling"] == predicted_coupling]
            selected[f"alignment_at_{q:g}"] = min(same, key=lambda r: r["validation_loss"])
        tune_rows.extend(rows)
        for policy, settings in selected.items():
            choices.append(dict(policy=policy, group=group["group"], pair=",".join(str(units[i]) for i in pair),
                                **settings))
        plans.append((group, pair, units, selected))

    save_rows("pair_rate_tuning.csv", tune_rows)
    save_rows("pair_rate_choices.csv", choices)
    lock = digest(OUT / "pair_rate_choices.csv")
    with np.load(path) as data:
        test_features = data["test_h"].astype(float)
        test_labels = data["test_y"]
    results = []
    for group, pair, units, selected in plans:
        register_laws(pair)
        test_stats = sufficient(test_features[:, units], test_labels)
        x = features[:, units]
        for fold, idx in enumerate(evaluation_sets):
            training = fit_moments(x[idx], labels[idx])
            train_stats = sufficient(x[idx], labels[idx])
            seen = {}
            for policy, s in selected.items():
                key = s["law"], s["eta"]
                if key not in seen:
                    fitted = trajectory(training, *key, (HORIZON,))[HORIZON]
                    seen[key] = float(risk(test_stats, fitted)), float(risk(train_stats, fitted))
                test_loss, train_loss = seen[key]
                results.append(dict(quartet_id=s["quartet_id"], group=group["group"], fold=fold,
                                    policy=policy, keep=s["keep"], coupling=s["coupling"], eta=s["eta"],
                                    test_loss=test_loss, train_loss=train_loss, gap=test_loss-train_loss))
    save_rows("pair_rate_test.csv", results)
    comparisons = {}
    for tag, iid, pair in [
        ("tuned_rates", "tuned_iid", "tuned_pair_allowed"),
        *[(f"keep_{q:g}", f"iid_at_{q:g}", f"pair_allowed_at_{q:g}") for q in KEEPS]
    ]:
        base = [r for r in results if r["policy"] == iid]
        alt = [r for r in results if r["policy"] == pair]
        for r, s in zip(base, alt):
            assert (r["quartet_id"], r["fold"]) == (s["quartet_id"], s["fold"])
        gains = np.array([r["test_loss"] - s["test_loss"] for r, s in zip(base, alt)])
        base_risk = float(np.mean([r["test_loss"] for r in base]))
        choices_at_tuning = [r for r in choices if r["policy"] == pair]
        iid_choices = [r for r in choices if r["policy"] == iid]
        comparisons[tag] = dict(
            iid_test_loss=base_risk, pair_allowed_test_loss=float(np.mean([r["test_loss"] for r in alt])),
            absolute_gain=float(gains.mean()), relative_gain=float(gains.mean()/base_risk),
            train_gain=float(np.mean([r["train_loss"] - s["train_loss"] for r, s in zip(base, alt)])),
            gap_gain=float(np.mean([r["gap"] - s["gap"] for r, s in zip(base, alt)])),
            better_equal_worse=[int(np.sum(gains>1e-12)), int(np.sum(np.abs(gains)<=1e-12)),
                                int(np.sum(gains < -1e-12))],
            fold_mean_gains=[float(gains[[r["fold"] == k for r in base]].mean()) for k in range(len(evaluation_sets))],
            iid_choices_quartets=dict(Counter(r["law"] for r in iid_choices)),
            pair_allowed_choices_quartets=dict(Counter(r["law"] for r in choices_at_tuning)))
        if tag in ("keep_0.5", "keep_0.8", "keep_0.95"):
            q = alt[0]["keep"]
            for alternative in ("always_shared", "alignment"):
                policy = f"{alternative}_at_{q:g}"
                other = [r for r in results if r["policy"] == policy]
                choices_other = [r for r in choices if r["policy"] == policy]
                comparisons[tag][alternative] = dict(
                    agreement_with_validation_choice=float(np.mean(
                        [r["coupling"] == s["coupling"] for r,s in zip(choices_other, choices_at_tuning)])),
                    gain_vs_iid=float(np.mean([r["test_loss"]-s["test_loss"] for r,s in zip(base, other)])),
                    gain_of_validation_selector_vs_this=float(np.mean(
                        [r["test_loss"]-s["test_loss"] for r,s in zip(other, alt)])))
    summary = dict(protocol="Exploratory replication on the same 72 overlapping MNIST quartets, T=100, exact conditional SGD-averaged squared test loss. For each quartet use 480 designated tuning examples plus 5,000 validation labels to tune all methods. Select the most frequently coactive pair on 5,000 calibration images. Freeze selections across eight disjoint 480-example evaluation fits. Reuses the previously explored MNIST test set.",
                   keeps=KEEPS, couplings=COUPLINGS, eta_grid=RATES, feature_sha256=digest(path),
                   choices_sha256=lock, comparisons=comparisons)
    (OUT / "pair_rate_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
