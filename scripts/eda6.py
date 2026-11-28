import pandas as pd, numpy as np
D='data/'
t=pd.read_csv(D+'test/task_a_rows.csv')
print('test nunique per feeder-day', t.groupby(['window_id','feeder_id']).complaints_24h.nunique().value_counts())
a=pd.read_csv(D+'train/task_a_labels.csv',parse_dates=['date']).sort_values(['feeder_id','date','block'])
a['prev_b3']=a.groupby('feeder_id').complaints_24h.shift(1)  # previous row (block-1 or prev day b3)
from sklearn.metrics import roc_auc_score
# value at prev day block 3
p=a[a.block==3][['feeder_id','date','complaints_24h']].copy(); p['date']+=pd.Timedelta('1D'); p=p.rename(columns={'complaints_24h':'c_snap'})
b=a.merge(p,on=['feeder_id','date']).dropna()
print('AUC snapshot-proxy', roc_auc_score(b.trip,b.c_snap), 'mean', b.c_snap.mean())
print(b.groupby('block').apply(lambda g: roc_auc_score(g.trip,g.complaints_24h)))
# pickup check
x=pd.read_parquet('/tmp/x_eda.parquet').sort_values(['feeder_id','t'])
x['shedfull']=x.off>=0.99
x['run']=x.groupby('feeder_id').shedfull.transform(lambda s: s.groupby((~s).cumsum()).cumsum())
x['k']=x.groupby('feeder_id').run.shift(1).fillna(0)
x['ref']=x.groupby('feeder_id').load.shift(24*7)
y=x[(~x.shedfull)&(x.off==0)&(x.load>0)&(x.ref>0)]
print(y.groupby(y.k.clip(upper=4)).apply(lambda g:(g.load/g.ref).median()))
