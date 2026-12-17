"""Verify paired runs and regenerate the small comparison table from aggregate metrics."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import t

ROOT=Path(__file__).resolve().parent

def read(folder):
    return json.loads((ROOT/folder/'metrics.json').read_text())

def compare():
    primary=read('geometry_diagnostics')
    secondary=read('geometry_pooled')
    for k in ('columns','correlations','seed','rates','methods','labels','repeats'):
        assert primary[k]==secondary[k]
    labels=primary['methods']
    rows=[]
    for n in ['500','2000','8000']:
        old=None
        for mode,m in [('per_output',primary),('pooled',secondary)]:
            data=m['cells'][n]
            draws=data['draws']
            mse=np.array([row['mse'] for row in draws])
            if old is not None:
                np.testing.assert_allclose(old[:,1],mse[:,0],atol=1e-14,rtol=0)
                np.testing.assert_allclose(old[:,3],mse[:,3],atol=1e-14,rtol=0)
            old=mse
            assert np.max(mse[:,11]-mse[:,6])<1e-14
            assert np.max(mse[:,12]-mse[:,6])<1e-14
            names=list(labels)
            if mode=='pooled':
                names.extend(['forced_individual','forced_nested','forced_triangle'])
                mse=np.column_stack((mse,np.array([row['forced_mse'] for row in draws])))
            for j,method in enumerate(names):
                # Forced rows use forced triangle as reference. Positive favors the reference.
                ref=6 if j<len(labels) else -1
                v=mse[:,j]-mse[:,ref]
                sd=t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
                interval=np.array([v.mean(),v.mean()-sd,v.mean()+sd])
                if method in data['minus_triangle']:
                    np.testing.assert_allclose(interval,data['minus_triangle'][method],rtol=0,atol=1e-14)
                rows.append([mode,n,method,names[ref],mse[:,j].mean(),*interval,100*v.mean()/mse[:,j].mean()])
            if mode=='pooled':
                v=mse[:,0]-mse[:,-1]
                sd=t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
                rows.append([mode,n,'independent','forced_triangle',mse[:,0].mean(),v.mean(),
                             v.mean()-sd,v.mean()+sd,100*v.mean()/mse[:,0].mean()])
            print(n,mode,'fallback draws',data['model_counts'][2][0],
                  'disjoint share',data['decision']['switch'][0],
                  'gain over base (%)',100*(1-mse[:,6].mean()/mse[:,0].mean()))
    with (ROOT/'geometry_comparisons.csv').open('w',newline='') as file:
        w=csv.writer(file,lineterminator="\n")
        w.writerow(['base_tuning','labels','comparator','reference','comparator_mse',
                    'comparator_minus_reference','ci_low','ci_high','relative_gain_pct'])
        w.writerows(rows)


if __name__=='__main__':
    compare()
