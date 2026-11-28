import pandas as pd, numpy as np
D='data/'
m=pd.read_csv(D+'train/meter_readings.csv',parse_dates=['ts'])
nz=m[m.load>0].copy(); nz['big']=nz.load>50; nz['mon']=nz.ts.dt.to_period('M')
t=nz.groupby(['feeder_id','mon']).big.mean().unstack()
print(t.loc[t.max(axis=1)>0].round(2).to_string())
tm=pd.read_csv(D+'test/meter_readings.csv',parse_dates=['ts'])
print('test big by feeder', tm[tm.load>50].groupby('feeder_id').window_id.nunique())
# duplicates detail
d=m[m.duplicated(['feeder_id','ts'],keep=False)].sort_values(['feeder_id','ts']); print(d.head(12)); 
dd=d.groupby(['feeder_id','ts']).load.agg(['min','max']); print((dd['max']-dd['min']).describe())
# gaps
m=m.drop_duplicates(['feeder_id','ts'])
cnt=m.groupby('feeder_id').size(); print('rows/feeder', cnt.describe())
print('first ts per feeder', m.groupby('feeder_id').ts.min().sort_values().tail(5))
print('zero load frac', (m.load==0).mean(), ' volt==0', (m.voltage_kv==0).mean())
print(pd.crosstab(m.load==0, pd.cut(m.voltage_kv,[-1,0.1,8,10,10.5,11,12])))
