import pandas as pd, numpy as np
D='data/'
x=pd.read_parquet('/tmp/x_eda.parquet')
ok=x[(x.load>0)&(x.off==0)]
w=ok.groupby(['feeder_id',pd.Grouper(key='t',freq='W')]).load.mean().unstack(0)
r=(w/w.shift(1)); 
big=(r>1.35)|(r<0.7)
print('weekly jumps:'); 
for f in w.columns:
    j=r.index[big[f]]
    if len(j): print(f, [(str(d.date()), round(r.loc[d,f],2)) for d in j][:6])
# monthly means for a peek
print(ok.groupby(['feeder_id',ok.t.dt.to_period('M')]).load.mean().unstack().round(1).to_string())
