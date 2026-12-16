"""Train a frozen MNIST representation on a disjoint subset of the official training set."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.model_selection import train_test_split
from torch import nn


DEFAULT_RAW = Path("/Users/mac/Documents/Documents/Nam4/SV/data/MNIST/raw")
SEED = 271828
EPOCHS = 16
BATCH_SIZE = 256
LEARNING_RATE = 0.0015


def read_idx(path, magic, dimensions):
    raw = path.read_bytes()
    header_size = 4 * (dimensions + 1)
    observed_magic, *shape = struct.unpack(">" + "I" * (dimensions + 1), raw[:header_size])
    if observed_magic != magic:
        raise ValueError(f"Incorrect IDX magic for {path}")
    array = np.frombuffer(raw, dtype=np.uint8, offset=header_size).reshape(shape)
    return array.copy(), hashlib.sha256(raw).hexdigest()


def make_splits(labels):
    rest = np.arange(len(labels))
    groups = {}
    for index, (name, size) in enumerate(
        [("pretrain_idx", 35_000), ("head_pool_idx", 15_000), ("val_idx", 5_000)]
    ):
        group, rest = train_test_split(
            rest, train_size=size, stratify=labels[rest], random_state=SEED + index
        )
        groups[name] = np.sort(group)
    groups["cal_idx"] = np.sort(rest)
    return groups


def pixels(images):
    return torch.from_numpy(images.reshape(len(images), -1)).float().div_(255.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    hashes = {}
    arrays = {}
    for name, magic, dims in [
        ("train-images-idx3-ubyte", 2051, 3),
        ("train-labels-idx1-ubyte", 2049, 1),
        ("t10k-images-idx3-ubyte", 2051, 3),
        ("t10k-labels-idx1-ubyte", 2049, 1),
    ]:
        arrays[name], hashes[name] = read_idx(args.raw_dir / name, magic, dims)
    train_y = arrays["train-labels-idx1-ubyte"]
    test_y = arrays["t10k-labels-idx1-ubyte"]
    splits = make_splits(train_y)
    x = pixels(arrays["train-images-idx3-ubyte"])
    y = torch.from_numpy(train_y).long()
    train_ids = torch.from_numpy(splits["pretrain_idx"])
    model = nn.Sequential(
        nn.Linear(784, 96), nn.ReLU(), nn.Linear(96, 32), nn.ReLU(), nn.Linear(32, 10)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(SEED + 5)
    history = []
    for epoch in range(EPOCHS):
        total_loss = 0.0
        order = train_ids[torch.randperm(len(train_ids), generator=generator)]
        for batch in order.split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
        history.append(total_loss / len(order))
        print(f"Epoch {epoch + 1:2d}  training cross-entropy {history[-1]:.4f}", flush=True)

    model.eval()
    with torch.no_grad():
        encoder, classifier = model[:-1], model[-1]
        train_h = torch.cat([encoder(chunk) for chunk in x.split(1024)])
        test_h = torch.cat([encoder(chunk) for chunk in pixels(arrays["t10k-images-idx3-ubyte"]).split(1024)])
        train_accuracy = (classifier(train_h[train_ids]).argmax(1) == y[train_ids]).float().mean().item()
        test_accuracy = (classifier(test_h).argmax(1).numpy() == test_y).mean().item()
        rms = train_h[train_ids].square().mean(0).sqrt()
        if (rms == 0).any():
            raise ValueError("A pretraining feature is identically zero.")
        train_h = train_h / rms
        test_h = test_h / rms
    feature_path = args.out / "mnist_features.npz"
    tmp = args.out / "mnist_features.pending.npz"
    np.savez_compressed(
        tmp, train_h=train_h.numpy(), test_h=test_h.numpy(),
        train_y=train_y, test_y=test_y, rms=rms.numpy(), **splits
    )
    tmp.replace(feature_path)
    torch.save(model.state_dict(), args.out / "mnist_encoder.pt")
    metadata = {
        "dataset": "Official MNIST IDX files, images flattened and scaled by 1/255",
        "sha256_inputs": hashes,
        "sha256_features": hashlib.sha256(feature_path.read_bytes()).hexdigest(),
        "architecture": "784-96-ReLU-32-ReLU-10, with biases; features are the last 32 ReLU outputs",
        "normalization": "Divide each activation by the RMS over pretrain_idx, without centering",
        "split_sizes": {key: len(ids) for key, ids in splits.items()},
        "split_class_counts": {key: np.bincount(train_y[ids], minlength=10).tolist() for key, ids in splits.items()},
        "training": {"seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "optimizer": "Adam",
                     "learning_rate": LEARNING_RATE, "weight_decay": 0, "dropout": 0, "cpu_threads": args.threads,
                     "selection": "Final fixed epoch. No validation or test checkpoint selection."},
        "accuracy_original_head": {"pretrain": train_accuracy, "official_test": test_accuracy},
        "pretraining_cross_entropy_by_epoch": history,
        "versions": {"numpy": np.__version__, "torch": torch.__version__, "scikit_learn": sklearn.__version__},
    }
    (args.out / "mnist_feature_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Pretraining accuracy {train_accuracy:.4f}, official test accuracy {test_accuracy:.4f}.")
    print(feature_path)


if __name__ == "__main__":
    main()
