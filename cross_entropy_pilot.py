"""Exploratory MNIST end-to-end fine-tuning with ordinary and coordinated masks.

Tune learning rates only on validation. Pair training subsets, head initialization,
minibatches and base mask uniforms. The multiclass cross-entropy objective can differ
between mask laws even if their single-, pair- and three-unit marginals agree.
"""

import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t
from torch import nn
from torch.nn import functional as F

from mnist_features import DEFAULT_RAW, pixels, read_idx

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
LAWS = ["iid50", "even50", "odd50", "iid75keep", "no_dropout"]
RATES = [0.002, 0.008, 0.032, 0.08]
EPOCHS, BATCH, TRAIN_SIZE = 8, 64, 960
TUNE_RUNS, EVAL_RUNS, SEED = 3, 12, 140726


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def groups_by_coactivation(features):
    # Each packed integer represents activation on calibration examples.
    bits = [int.from_bytes(np.packbits(col > 0).tobytes(), "little") for col in features.T]
    scored = []
    for i, j, k, l in itertools.combinations(range(len(bits)), 4):
        count = (bits[i] & bits[j] & bits[k] & bits[l]).bit_count()
        scored.append((-count, (i, j, k, l)))
    result, used = [], set()
    for minus_count, group in sorted(scored):
        if used.isdisjoint(group):
            result.append((group, -minus_count / len(features)))
            used.update(group)
    return result


def mask(values, uniforms, law, grouped):
    if law == "no_dropout":
        return values
    q = 0.75 if law == "iid75keep" else 0.5
    keep = uniforms < q
    if law in ("even50", "odd50"):
        bit = keep[:, grouped[:, 0]] ^ keep[:, grouped[:, 1]] ^ keep[:, grouped[:, 2]]
        keep[:, grouped[:, 3]] = ~bit if law == "odd50" else bit
    return values * keep / q


def fit(train_x, train_y, checkpoint, indices, subset_id, grouped, law, rate):
    # Reload the same feature extractor for every method. Replace the pretrained
    # classifier, including its bias, with a fresh identical head within each pair.
    torch.manual_seed(SEED + subset_id)
    model = nn.Sequential(nn.Linear(784, 96), nn.ReLU(), nn.Linear(96, 32), nn.ReLU(),
                          nn.Linear(32, 10))
    model.load_state_dict(checkpoint)
    nn.init.normal_(model[-1].weight, std=0.02)
    nn.init.zeros_(model[-1].bias)
    opt = torch.optim.SGD(model.parameters(), lr=rate, momentum=0.9)
    x, y = train_x[indices], train_y[indices]
    order_generator = torch.Generator().manual_seed(SEED + 1000 + subset_id)
    mask_generator = torch.Generator().manual_seed(SEED + 2000 + subset_id)
    encoder, head = model[:-1], model[-1]
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(x), generator=order_generator).split(BATCH):
            opt.zero_grad(set_to_none=True)
            h = encoder(x[batch])
            uniforms = torch.rand(h.shape, generator=mask_generator)
            scores = head(mask(h, uniforms, law, grouped))
            F.cross_entropy(scores, y[batch]).backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def metrics(model, x, y):
    scores = torch.cat([model(chunk) for chunk in x.split(1024)])
    return dict(nll=float(F.cross_entropy(scores, y)),
                accuracy=float((scores.argmax(1) == y).double().mean()))


def summarize(rows, mode):
    subset = [r for r in rows if r["mode"] == mode]
    reference = {r["split_id"]: r for r in subset if r["law"] == "iid50"}
    measures = {}
    for law in sorted({r["law"] for r in subset}):
        one = [r for r in subset if r["law"] == law]
        item = {"seeds": len(one)}
        for key in ("nll", "accuracy"):
            values = np.array([r[key] for r in one])
            delta = np.array([r[key] - reference[r["split_id"]][key] for r in one])
            half = t.ppf(0.975, len(one)-1) * delta.std(ddof=1) / np.sqrt(len(one))
            item[key] = float(values.mean())
            item[key + "_minus_iid50"] = float(delta.mean())
            item[key + "_paired_95ci"] = [float(delta.mean() - half), float(delta.mean() + half)]
        measures[law] = item
    return measures


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(HERE / "data/mnist_features.npz") as z:
        groups = groups_by_coactivation(z["train_h"][z["cal_idx"]])
        train_y = torch.from_numpy(z["train_y"].astype(np.int64))
        pool = z["head_pool_idx"]
        val = z["val_idx"]
    grouped = torch.tensor([x[0] for x in groups])
    raw_images, _ = read_idx(DEFAULT_RAW / "train-images-idx3-ubyte", 2051, 3)
    train_x = pixels(raw_images)
    rng = np.random.default_rng(SEED)
    ids = rng.permutation(pool)[:(TUNE_RUNS + EVAL_RUNS)*TRAIN_SIZE]
    subsets = ids.reshape(TUNE_RUNS + EVAL_RUNS, TRAIN_SIZE)
    np.savez_compressed(OUT / "cross_entropy_splits.npz", subsets=subsets, val=val)
    checkpoint = torch.load(HERE / "data/mnist_encoder.pt", map_location="cpu", weights_only=True)
    tune, selected = [], {}
    for law in LAWS:
        scores = []
        for rate in RATES:
            per_rate = []
            for i in range(TUNE_RUNS):
                model = fit(train_x, train_y, checkpoint, subsets[i], i, grouped, law, rate)
                metric = metrics(model, train_x[val], train_y[val])
                tune.append(dict(law=law, rate=rate, split_id=i, **metric))
                per_rate.append(metric["nll"])
            scores.append(np.mean(per_rate))
        selected[law] = RATES[int(np.argmin(scores))]
        print(law, "selected lr", selected[law], "validation NLL", np.round(scores, 4), flush=True)
    write_rows(OUT / "cross_entropy_tuning.csv", tune)
    plan = dict(epochs=EPOCHS, batch=BATCH, steps=EPOCHS * TRAIN_SIZE // BATCH,
                example_count=TRAIN_SIZE, training_seed=SEED, rates=RATES, selected_rates=selected,
                tuning_splits=TUNE_RUNS, test_runs=EVAL_RUNS, grouped=[list(g) for g, _ in groups],
                calibration_joint_positive_frequency=[freq for _, freq in groups],
                optimizer="Plain SGD with momentum 0.9 and zero weight decay; all encoder/readout weights trainable",
                classifier_init="All runs start from 35k-pretrained encoder and freshly initialized classifier; zero bias, N(0,.02^2) weights",
                splits="First three 960-image head sets tune; next twelve disjoint head sets for evaluation. Official val_idx used for tuning, MNIST official test for aggregate metrics.",
                uncertainty="Paired 95% Student-t intervals across 12 head-training runs, conditional on fixed trunk pretraining and fixed test examples",
                control="Fixed grouping from frozen initial calibration activations; masks independently redrawn per example and group",
                common_randomness="Shared base uniforms, head initialization, training subsets, epoch order across comparisons",
                hypothesis="Comparison under end-to-end cross-entropy is exploratory; the mask-averaged expected objective can depend on higher mask moments")
    (OUT / "cross_entropy_protocol.json").write_text(json.dumps(plan, indent=2)+"\n")
    test_x = pixels(read_idx(DEFAULT_RAW / "t10k-images-idx3-ubyte", 2051, 3)[0])
    test_y = torch.tensor(read_idx(DEFAULT_RAW / "t10k-labels-idx1-ubyte", 2049, 1)[0], dtype=torch.long)
    rows = []
    for i in range(TUNE_RUNS, TUNE_RUNS+EVAL_RUNS):
        for law in LAWS:
            methods = {"tuned": selected[law]}
            if law in ("iid50", "even50", "odd50"):
                methods["matched_lr"] = selected["iid50"]
            recorded = {}
            for mode, rate in methods.items():
                if rate not in recorded:
                    model = fit(train_x, train_y, checkpoint, subsets[i], i, grouped, law, rate)
                    recorded[rate] = metrics(model, test_x, test_y)
                rows.append(dict(law=law,mode=mode,rate=rate,split_id=i,**recorded[rate]))
        print("Evaluated paired split", i, flush=True)
    write_rows(OUT / "cross_entropy_test.csv", rows)
    summary = {mode:summarize(rows,mode) for mode in ("matched_lr","tuned")}
    (OUT / "cross_entropy_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary["tuned"], indent=2),flush=True)


if __name__ == "__main__":
    main()
