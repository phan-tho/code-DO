"""Exploratory parity-order experiment, designed after the four-way results.

At common q=.5 and the quartet-specific T=100 iid-selected learning rate, constrain
the most frequently coactive pair or triple within each original quartet. Every
other mask bit is independent. Even pair=shared and odd pair=complementary.
"""
import csv
import itertools
import json
import numpy as np
from threadpoolctl import threadpool_limits
from quartet_pilot import (BITS, HERE, OUT, MOMENTS, SELECTION, folds, fit_moments,
                           trajectory, risk, sufficient, save_rows, digest)

T = 100


def register_masks(subset):
    for k,name in enumerate(("even","odd")):
        bits=BITS[(BITS[:,subset].sum(1) % 2)==k]
        z=2*bits; w=np.ones(len(z))/len(z)
        MOMENTS[name] = [np.einsum("m,"+",".join("m"+c for c in idxs)+"->"+idxs,w,
                                   *([z]*len(idxs))) for idxs in ("i","ij","ijk","ijkl")]
        np.testing.assert_allclose(MOMENTS[name][0],MOMENTS["iid50"][0])
        if len(subset)==3:
            np.testing.assert_allclose(MOMENTS[name][1],MOMENTS["iid50"][1])


def main():
    with (OUT/"quartet_groups.csv").open() as f: groups=list(csv.DictReader(f))
    with (OUT/"quartet_tuning.csv").open() as f:
        rates={int(r["quartet_id"]):float(r["eta"]) for r in csv.DictReader(f)
               if int(r["T"])==T and r["law"]=="iid50"}
    with np.load(HERE/"data/mnist_features.npz") as f:
        X=f["train_h"].astype(float); y=f["train_y"]
        sets=folds(y,f["head_pool_idx"])[1:]; cal=f["cal_idx"]; val=f["val_idx"]
    rows=[]; saved=[]; four_order=[]
    for g in groups:
        qid=int(g["quartet_id"]); original=list(map(int,g["units"].split(",")))
        x=X[:,original]; fired=x[cal]>0
        C=x[cal].T@x[cal]/len(cal); valstat=sufficient(x[val],y[val]); eta=rates[qid]
        bases=[fit_moments(x[idx],y[idx]) for idx in sets]
        baselines=[trajectory(base,"iid50",eta,(T,))[T] for base in bases]
        for order in (2,3):
            candidates=list(itertools.combinations(range(4),order))
            freq=[np.mean(np.all(fired[:,sub],axis=1)) for sub in candidates]
            pos=int(np.argmax(freq)); sub=candidates[pos]; register_masks(sub)
            for fold,base in enumerate(bases):
                iid=baselines[fold]
                mom={"iid":iid,**{name:trajectory(base,name,eta,(T,))[T] for name in ("even","odd")}}
                if order==3:
                    for w,p in mom.values(): np.testing.assert_allclose(w,iid[0],atol=1e-12)
                    scores={s:float(np.sum(C*(v[1]-iid[1]))) for s,v in mom.items()}
                    source="unlabeled_cal"
                else:
                    scores={s:float(risk(valstat,v)-risk(valstat,iid)) for s,v in mom.items()}
                    source="labeled_val"
                best=min(scores,key=scores.get)
                rows.append(dict(quartet_id=qid,group=g["group"],subset=",".join(str(original[k]) for k in sub),
                                 order=order,cal_joint_active=freq[pos],fold=fold,T=T,eta=eta,
                                 selection_source=source,selection=best,score_even_minus_odd=scores["even"]-scores["odd"]))
                saved.append(mom)
    save_rows("quartet_order_predictions.csv",rows)
    with np.load(HERE/"data/mnist_features.npz") as f:
        Xt=f["test_h"].astype(float); yt=f["test_y"]
    teststats={int(g["quartet_id"]):sufficient(Xt[:,list(map(int,g["units"].split(",")))],yt) for g in groups}
    for row,mom in zip(rows,saved):
        R={k:risk(teststats[row["quartet_id"]],v) for k,v in mom.items()}
        row.update({"test_"+a:float(b) for a,b in R.items()})
        C,B,y2=teststats[row["quartet_id"]]
        for k,(w,p) in mom.items():
            row["test_mean_predictor_"+k]=float(y2-2*np.sum(w*B)+np.sum(C*(w@w.T)))
            row["test_variance_"+k]=float(np.sum(C*(p-w@w.T)))
        sel=row["selection"]; row["test_mean_component_gain"]=row["test_mean_predictor_iid"]-row["test_mean_predictor_"+sel]
        row["test_variance_component_gain"]=row["test_variance_iid"]-row["test_variance_"+sel]
        row["test_even_minus_odd"]=float(R["even"]-R["odd"])
        row["test_iid_minus_selected"]=float(R["iid"]-R[row["selection"]])
        row["test_iid_minus_oracle"]=float(R["iid"]-min(R.values()))
    save_rows("quartet_order_test.csv",rows)
    with (OUT/"quartet_test.csv").open() as f: prev=[r for r in csv.DictReader(f) if int(r["T"])==T]
    for r in prev:
        rows.append(dict(order=4, group=r["group"], fold=int(r["fold"]),test_iid=float(r["test_iid50"]),
                         selection=r["selected"].replace("50",""),selection_source="unlabeled_cal",
                         test_even=float(r["test_even50"]),test_odd=float(r["test_odd50"]),
                         score_even_minus_odd=float(r["cal_even_minus_odd"]),
                         test_mean_component_gain=0.,test_variance_component_gain=float(r["test_iid_minus_selected"]),
                         **{k:float(r[k]) for k in ("test_even_minus_odd","test_iid_minus_selected","test_iid_minus_oracle")}))
    out=[]
    for order in (2,3,4):
        for group in ("all","random","pair_matched","high_coactivation"):
            use=[r for r in rows if r["order"]==order and (group=="all" or r["group"]==group)]
            def a(k):return np.array([r[k] for r in use])
            obs=a("test_even_minus_odd"); scores=a("score_even_minus_odd"); gains=a("test_iid_minus_selected")
            out.append(dict(order=order,group=group,n=len(use),selection_source=use[0]["selection_source"],
                            sign_accuracy=float(np.mean(np.sign(obs)==np.sign(scores))),
                            even_better_count=int(np.sum(obs<0)),pearson=float(np.corrcoef(obs,scores)[0,1]),
                            mean_abs_test_contrast=float(np.abs(obs).mean()),median_abs_test_contrast=float(np.median(np.abs(obs))),
                            mean_iid=float(a("test_iid").mean()),mean_even=float(a("test_even").mean()),mean_odd=float(a("test_odd").mean()),
                            mean_selected=float((a("test_iid")-gains).mean()),
                            mean_gain=float(gains.mean()),mean_gain_from_mean_predictor=float(a("test_mean_component_gain").mean()),
                            mean_gain_from_variance=float(a("test_variance_component_gain").mean()),relative_gain=float(gains.mean()/a("test_iid").mean()),
                            mean_oracle_gain=float(a("test_iid_minus_oracle").mean()),
                            selections={law:int(np.sum(a("selection")==law)) for law in ("iid","even","odd")}))
    result=dict(exploratory=True,seed_splits="identical to quartet_pilot",quartet_specific_eta="iid50 tuned at T=100, reused for every order and parity",
                predictions_sha256=digest(OUT/"quartet_order_predictions.csv"),metrics=out)
    (OUT/"quartet_order_summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps([r for r in out if r["group"]=="all"],indent=2))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
