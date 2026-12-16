"""Exploratory calibration of cheap mask rankings on held-out MNIST quartets."""
import csv
import itertools
import json

import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from quartet_pilot import HERE, OUT, folds, save_rows


def main():
    with (OUT / "quartet_test.csv").open() as f:
        outcomes = [r for r in csv.DictReader(f) if int(r["T"]) == 100]
    with (OUT / "quartet_groups.csv").open() as f:
        groups = {row["quartet_id"]: row for row in csv.DictReader(f)}
    with np.load(HERE / "data/mnist_features.npz") as f:
        h=f["train_h"].astype(float); labels=f["train_y"]; pool=f["head_pool_idx"]
        cal=f["cal_idx"]
    parts=folds(labels,pool)[1:]
    rows=[]
    for row in outcomes:
        qid=row["quartet_id"]; fold=int(row["fold"]); ids=parts[fold]
        quartet=list(map(int,groups[qid]["units"].split(",")))
        x=h[np.ix_(ids,quartet)]
        target = np.eye(10)[labels[ids]]-.1
        G=x.T@x/len(ids); cross=x.T@target/len(ids)
        second = G + np.diag(G.diagonal())
        C = h[np.ix_(cal,quartet)].T@h[np.ix_(cal,quartet)]/len(cal)
        eta=float(row["iid50_eta"])
        w=np.zeros((4,10))
        powers = [np.linalg.matrix_power(np.eye(4)-eta*second,k) for k in range(101)]
        prod=np.prod(x,axis=1).mean()
        def score(W,P):
            W2=W@W.T
            total=0.
            for i,j in itertools.combinations(range(4),2):
                k,l = [t for t in range(4) if t not in (i,j)]
                total+=W2[i,j]*P[k,l]
            return 8*eta**2*prod*total
        cumulative=0.
        for t in range(100):
            A=powers[99-t]
            cumulative+=score(w,A.T@C@A)
            w+=eta*(cross-second@w)
        observed=float(row["test_even_minus_odd"])
        rows.append(dict(quartet_id=qid,fold=fold,T=100,observed=observed,
                         exact=float(row["cal_even_minus_odd"]),
                         endpoint=score(w,C),mean_path=cumulative,
                         iid=float(row["test_iid50"]),
                         even=float(row["test_even50"]),odd=float(row["test_odd50"])))
    save_rows("cheap_selector.csv",rows)
    actual=np.array([row["observed"] for row in rows])
    iid=np.array([r["iid"] for r in rows]);even=np.array([r["even"] for r in rows]);odd=np.array([r["odd"] for r in rows])
    metrics={}
    for name in ("exact","endpoint","mean_path"):
        pred=np.array([row[name] for row in rows])
        metrics[name]={"sign_accuracy":np.mean(np.sign(pred)==np.sign(actual)),
                       "spearman":spearmanr(pred,actual).statistic,
                       "mean_abs_error":np.mean(np.abs(actual-pred)),
                       "gain_vs_independent":np.mean(iid-np.where(pred>0,odd,even))}
    result={"scope":"Post-hoc descriptive stress test. Terminal local score and cumulative mean-path approximation select between two laws, fixed common iid50 learning rate per quartet at 100 steps. No tuning of proxy parameters.","cases": len(actual),"metrics":metrics}
    (OUT/"cheap_selector_summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    with threadpool_limits(1):
        main()
