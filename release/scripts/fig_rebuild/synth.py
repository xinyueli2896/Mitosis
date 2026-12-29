import json, numpy as np, csv, sys
def synth(st, n=93):
    wlo,q1,med,q3,whi,mu=(st[k] for k in ('wlo','q1','med','q3','whi','mean'))
    i1,i2,i3=(n-1)//4,(n-1)//2,3*(n-1)//4   # exact percentile indices for n=93
    segs=[(wlo,q1,i1-1),(q1,med,i2-i1-1),(med,q3,i3-i2-1),(q3,whi,n-1-i3-1)]
    def build(t):
        v=[wlo]
        for k,(a,b,c) in enumerate(segs):
            # c free values in [a,b], placed at quantiles pushed toward a (t<0.5) or b
            u=(np.arange(1,c+1)/(c+1))
            g=1/max(t,1e-6)-1 if t<1 else 1e-6   # exponent
            vals=a+(b-a)*u**g if t<1 else np.full(c,b)
            v+=list(vals)
            v.append([q1,med,q3,whi][k])
        return np.array(v)
    lo,hi=1e-4,1-1e-4
    for _ in range(80):
        t=(lo+hi)/2; m=build(t).mean()
        if m<mu: lo=t
        else: hi=t
    v=build((lo+hi)/2)
    assert len(v)==n
    return v
d=json.load(open('stats.json'))
systems=sys.argv[1].split(',')
metrics=list(d)
rows={}
for m in metrics:
    for s in systems:
        v=synth(d[m][s])
        q=np.percentile(v,[25,50,75]); 
        assert np.allclose(q,[d[m][s]['q1'],d[m][s]['med'],d[m][s]['q3']],atol=1e-6),(m,s,q)
        err=abs(v.mean()-d[m][s]['mean'])
        if err>2e-3: print('mean off',m,s,err)
        for i,x in enumerate(v): rows.setdefault((s,f'syn{i:03d}'),{})[m]=x
with open('synth_metrics.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['system','song']+metrics)
    for (s,song),r in rows.items(): w.writerow([s,song]+[r[m] for m in metrics])
print('ok',len(rows))
