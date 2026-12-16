"""Fixed-learning-rate and scalar feature-geometry controls for the quartet pilot.

These diagnostic controls were specified after the main result. Sampling and groups
are identical to quartet_pilot.py and no new fitted hyperparameter uses test scores.
"""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from quartet_pilot import (OUT, HERE, HORIZONS, SELECTION, folds, choose_quartets, fit_moments,
                           save_rows,sufficient,trajectory,risk)


def main():
    import csv
    with (OUT/"quartet_tuning.csv").open() as f:
        rates={int(r["quartet_id"]):float(r["eta"]) for r in csv.DictReader(f)
               if int(r["T"])==100 and r["law"]=="iid50"}
    with np.load(HERE/"data/mnist_features.npz") as f:
        X=f["train_h"].astype(float); y=f["train_y"]; XT=f["test_h"].astype(float); yt=f["test_y"]
        sets=folds(y,f["head_pool_idx"])[1:]; cal=f["cal_idx"]
    groups=choose_quartets(X[cal]); rows=[]
    for g in groups:
        idx=list(map(int,g["units"].split(","))); x=X[:,idx]; xte=XT[:,idx]
        qid=g["quartet_id"]; eta=rates[qid]
        c=x[cal].T@x[cal]/len(cal); st=sufficient(xte,yt)
        for k,ids in enumerate(sets):
            base=fit_moments(x[ids],y[ids])
            trajectories={s:trajectory(base,s,eta,HORIZONS) for s in SELECTION}
            for t in HORIZONS:
                w, P = trajectories["iid50"][t]
                diffs={s:trajectories[s][t][1]-P for s in SELECTION}
                actual=risk(st,trajectories["even50"][t])-risk(st,trajectories["odd50"][t])
                D=diffs["even50"]-diffs["odd50"]
                metrics=dict(test_even_minus_odd=float(actual),pred_cal=float(np.sum(c*D)),
                             pred_identity=float(np.trace(D)),pred_fit=float(np.sum(base[0]*D)))
                rows.append(dict(quartet_id=qid, group=g["group"],fold=k,T=t,eta=eta,**metrics))
    save_rows("quartet_controls.csv",rows)
    summary=[]
    for t in HORIZONS:
        r=[row for row in rows if row["T"]==t]
        yy=np.array([x["test_even_minus_odd"] for x in r]); ll={}
        for key in ("pred_cal","pred_identity","pred_fit"):
            xx=np.array([x[key] for x in r]); ll[key]=dict(nonzero=int(np.sum(xx!=0.)),raw_sign_accuracy=float(np.mean(np.sign(xx)==np.sign(yy))),
                                                          median_abs_score=float(np.median(abs(xx))),mae=float(np.mean(abs(xx-yy))))
        summary.append(dict(T=t,n=len(r),even_wins=int(np.sum(yy<0)),median_abs_effect=float(np.median(abs(yy))),scores=ll))
    (OUT/"quartet_controls_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
