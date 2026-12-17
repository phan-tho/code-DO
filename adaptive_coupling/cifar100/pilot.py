"""CIFAR-100 frozen-feature experiment. See the sibling protocol for estimands."""

import hashlib
import itertools
import json
import pickle
import time
from pathlib import Path

import numpy as np
from scipy.stats import t as student
from threadpoolctl import threadpool_limits


INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
START = time.monotonic()
SEED = 161226
RATES = np.array([1., .99, .975, .95, .9, .85, .8, .75, .65, .5, .35, .2, .1, .05])
PATTERNS = np.array(list(itertools.product([0, 1, -1], repeat=4)))
NAMES = ["independent", "axis", "validation_same_rate", "validation_joint", "shared",
         "opposed", "axis_from_shared", "tuned_shared", "hindsight_same_rate"]
REPEATS = 24


def log(*args):
    message = f"{time.monotonic()-START:.1f}s " + " ".join(map(str, args))
    print(message, flush=True)
    with (OUTPUT / "run.log").open("a") as stream:
        print(message, file=stream)


def load_batch(split):
    path = next(p for p in INPUT.rglob(split) if p.is_file() and (p.parent / "meta").exists())
    with path.open("rb") as f:
        obj = pickle.load(f, encoding="latin1")
    return obj["data"].reshape(-1, 3, 32, 32), np.asarray(obj["fine_labels"])


def encoder():
    import torch
    from torchvision.models import resnet18

    path = next(INPUT.rglob("resnet18.pth"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    log("device", torch.cuda.get_device_name(), "torch", torch.__version__, "weight SHA256", digest)
    if digest != "5c106cde386e87d4033832f2996f5493238eda96ccf559d1d62760c4de0613f8":
        raise ValueError("Unexpected legacy ResNet-18 weights")
    model = resnet18(weights=None)
    # The pinned PyTorch resnet18-5c106cde checkpoint uses legacy tar storage.
    weights = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(weights)
    model.fc = torch.nn.Identity()
    return model.eval().to("cuda", memory_format=torch.channels_last)


def encode(model, raw):
    import torch
    from torch.nn.functional import interpolate

    mean = torch.tensor([.485, .456, .406], device="cuda")[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device="cuda")[None, :, None, None]
    rows = []
    with torch.inference_mode():
        for offset in range(0, len(raw), 256):
            x = torch.as_tensor(raw[offset:offset+256].copy(), device="cuda").float()/255
            x = interpolate(x, size=(160, 160), mode="bilinear", align_corners=False)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(((x-mean)/std).contiguous(memory_format=torch.channels_last))
            rows.append(out.float().cpu().numpy())
    features = np.concatenate(rows).astype(float)
    assert np.isfinite(features).all()
    return features


def choose_features(cal):
    scale = cal.std(axis=0)
    eligible = np.argsort(-scale)[:256]
    corr = np.corrcoef(cal[:, eligible].T)
    left, right = np.triu_indices(len(corr), 1)
    chosen, correlations = [], []
    for k in np.argsort(-corr[left, right]):
        i, j = eligible[left[k]], eligible[right[k]]
        if i in chosen or j in chosen:
            continue
        chosen.extend([i, j])
        correlations.append(corr[left[k], right[k]])
        if len(chosen) == 8:
            break
    chosen.extend([i for i in eligible if i not in chosen][:120])
    return np.array(chosen), np.array(correlations)


def moments(x, y):
    z = np.column_stack((x, np.ones(len(x))))
    return z.T @ z/len(z), z.T @ y/len(z), y.mean(axis=0)


def changes(G, xy, q):
    """All 81 solutions are base + U @ update with eight columns of U."""
    odds = 1/q-1
    M = G + odds*np.diag(np.r_[G.diagonal()[:-1], 0.])
    inverse = np.linalg.inv(M)
    base, U = inverse @ xy, inverse[:, :8]
    i = np.arange(0, 8, 2)
    cov = np.where(PATTERNS > 0, odds, np.where(PATTERNS < 0, -min(odds**2, 1.), 0.))
    block = np.zeros((len(PATTERNS), 8, 8))
    block[:, i, i+1] = block[:, i+1, i] = G[i, i+1]*cov
    correction = np.linalg.solve(np.eye(8)+block @ U[:8], -block @ base[:8])
    return base, U, correction


def menu(train, valid):
    G, xy, _ = train
    T, ty, yy = valid
    scores, coefs = [], []
    for q in RATES:
        b, U, step = changes(G, xy, q)
        base = (b*(T @ b - 2*ty)).sum(axis=0)+yy
        linear = 2*U.T @ (T @ b - ty)
        scores.append(base + (step*((U.T @ T @ U) @ step + linear)).sum(axis=1))
        coefs.append((b, U, step))
    return np.array(scores), coefs


def fold_scores(x, y):
    total = 0.
    for fold in range(4):
        valid = np.arange(len(x)) % 4 == fold
        total = total + menu(moments(x[~valid], y[~valid]), moments(x[valid], y[valid]))[0]/4
    return total


def identify(x, y):
    G, xy, _ = moments(x, y)
    ols = np.linalg.solve(G, xy)
    i = np.arange(0, 8, 2)
    scale = np.sqrt(G.diagonal())
    r = G[i, i+1]/(scale[i]*scale[i+1])
    u, w = scale[i,None]*ols[i], scale[i+1,None]*ols[i+1]
    plus = (1+r[:,None])*(u+w)**2
    minus = (1-r[:,None])*(u-w)**2
    return np.where(plus >= minus, -1, 1)


def pattern_ids(signs):
    return (np.where(signs == -1, 2, signs)*np.array([27,9,3,1])[:,None]).sum(axis=0)


def choose(scores, signs):
    tasks = np.arange(scores.shape[-1])
    rate = scores[:,0].argmin(axis=0)
    conditional = scores[rate,:,tasks].argmin(axis=1)
    joint = np.unravel_index(scores.reshape(-1,len(tasks)).argmin(axis=0), scores.shape[:2])
    shared_rate = scores[:,40].argmin(axis=0)
    iid = np.zeros_like(rate)
    shared = np.full_like(rate, 40)
    opposed = np.full_like(rate, 80)
    axis = pattern_ids(signs)
    return np.array([(rate,iid), (rate,axis), (rate,conditional), joint,
                     (rate,shared), (rate,opposed), (shared_rate,axis), (shared_rate,shared)])


def interval(data):
    delta = student.ppf(.975, len(data)-1)*np.std(data, ddof=1)/np.sqrt(len(data))
    return [float(np.mean(data)), float(np.mean(data)-delta), float(np.mean(data)+delta)]


def preference_summary(prediction, truth):
    """Within each draw and pair, compare actual matches to a uniform task permutation."""
    observed = np.sign(truth)
    predicted = np.sign(prediction)
    hits = .5 + .5*predicted*observed
    shuffled = .5 + .5*predicted.mean(axis=2, keepdims=True)*observed
    def weighted(values):
        return (values*np.abs(truth)).sum(axis=(1,2)) / np.abs(truth).sum(axis=(1,2))
    return dict(accuracy=interval(hits.mean(axis=(1,2))),
                weighted_accuracy=interval(weighted(hits)),
                shuffled=interval(shuffled.mean(axis=(1,2))),
                lift=interval((hits-shuffled).mean(axis=(1,2))),
                weighted_lift=interval(weighted(hits-shuffled)))


def endpoints(scores, rate):
    # Shared minus opposed when exactly one pair changes.
    return scores[rate,[27,9,3,1]] - scores[rate,[54,18,6,2]]


def summary(rows):
    risks, forecasts, signs, test_diff, rates, halves = map(np.stack, zip(*rows))
    avg = risks.mean(axis=2)
    keys = [(0,1),(0,2),(0,3),(2,1),(3,1),(4,1),(5,1),(0,6),(7,6),(0,8)]
    comparisons = {NAMES[i]+"_minus_"+NAMES[j]: interval(avg[:,i]-avg[:,j]) for i,j in keys}
    result = dict(mean_mse=dict(zip(NAMES, avg.mean(axis=0).tolist())), contrasts=comparisons,
                  iid_rate=float(rates.mean()), axis_worse_fraction=float((avg[:,1]>avg[:,0]).mean()),
                  mean_shared_minus_opposed=test_diff.mean(axis=0).tolist(),
                  mean_cv_shared_minus_opposed=forecasts.mean(axis=0).tolist(),
                  number_favoring_shared=(test_diff.mean(axis=0)<0).sum(axis=1).tolist(),
                  mean_by_draw=avg.tolist())
    for name, pred in (("axis", -signs), ("direct", forecasts)):
        stats = preference_summary(pred, test_diff)
        result.update({name+"_"+key: value for key, value in stats.items()})
    result["always_opposed_accuracy"] = interval((.5+.5*np.sign(test_diff)).mean(axis=(1,2)))
    result["test_half_sign_agreement"] = interval(
        (.5+.5*np.sign(halves[:,0])*np.sign(halves[:,1])).mean(axis=(1,2)))
    return result


def main():
    model = encoder()
    raw, labels = load_batch("train")
    assert len(raw)==50000 and np.unique(labels).size==100
    features = encode(model, raw)
    order = np.random.default_rng(SEED).permutation(len(raw))
    cal, pool = order[:5000], order[5000:]
    cols, corr = choose_features(features[cal])
    mean, sd = features[cal][:,cols].mean(0), features[cal][:,cols].std(0)
    x = (features[:,cols]-mean)/sd
    y = np.eye(100)[labels]
    log("pair ids", cols[:8], "r", corr)
    decisions = {}
    for n in (2000, 500, 8000):
        rng = np.random.default_rng(SEED+n)
        decisions[n] = []
        for _ in range(REPEATS):
            ids = rng.choice(pool,n,replace=False)
            scores = fold_scores(x[ids], y[ids])
            signs = identify(x[ids], y[ids])
            decisions[n].append((ids, choose(scores,signs), signs, endpoints(scores,7)))
        log("training decisions ready", n)
    log("all choices frozen, opening test set")
    images, digits = load_batch("test")
    tx = (encode(model, images)[:,cols]-mean)/sd
    assert len(tx)==10000
    ty = np.eye(100)[digits]
    held = moments(tx,ty)
    halves = [moments(tx[ids], ty[ids]) for ids in
              np.array_split(np.random.default_rng(SEED+10).permutation(len(tx)), 2)]
    result = dict(seed=SEED, repeats=REPEATS, columns=cols.tolist(), correlations=corr.tolist(),
                  rates=RATES.tolist(), methods=NAMES, cells={})
    for n, reps in decisions.items():
        rows = []
        tasks = np.arange(100)
        for ids, selected, signs, forecast in reps:
            scores, fits = menu(moments(x[ids],y[ids]), held)
            if not rows:
                base, U, delta = fits[7]
                pred = np.column_stack((tx, np.ones(len(tx)))) @ (base+U @ delta[57])
                np.testing.assert_allclose(((pred-ty)**2).mean(0), scores[7,57], atol=1e-10)
            rate = selected[0,0]
            losses = scores[selected[:,0],selected[:,1],tasks]
            oracle = scores[rate,:,tasks].min(axis=1)
            base, U, delta = fits[7]
            candidates = base + U @ delta[[27,9,3,1,54,18,6,2]]
            half_diffs = []
            for gram, cross, yy in halves:
                loss = (candidates*(gram @ candidates-2*cross)).sum(axis=1) + yy
                half_diffs.append(loss[:4]-loss[4:])
            np.testing.assert_allclose(np.mean(half_diffs,axis=0), endpoints(scores,7), atol=1e-10)
            rows.append((np.vstack([losses, oracle]), forecast, signs, endpoints(scores,7),
                         RATES[rate], half_diffs))
        result["cells"][n] = summary(rows)
        log("evaluated", n, result["cells"][n]["mean_mse"])
    (OUTPUT / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    log("complete")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
