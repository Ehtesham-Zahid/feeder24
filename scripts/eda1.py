import pandas as pd, numpy as np
D='data/'
f=pd.read_csv(D+'feeders.csv'); print(f.to_string())
m=pd.read_csv(D+'train/meter_readings.csv',parse_dates=['ts'])
print(m.describe())
m=m.sort_values(['feeder_id','ts'])
# kW periods
for fid in ['F04','F13']:
    g=m[m.feeder_id==fid].copy(); g['big']=g.load>100
    ch=g.big.ne(g.big.shift()).cumsum()
    print(fid, g.groupby(ch).agg(start=('ts','min'),end=('ts','max'),big=('big','first'),n=('ts','size')).to_string())
# duplicates
d=m[m.duplicated(['feeder_id','ts'],keep=False)].head(10); print(d)
# ts coverage
print('range',m.ts.min(),m.ts.max(), 'expected rows', 40*((m.ts.max()-m.ts.min())/pd.Timedelta('1h')+1), len(m))
print('zeros frac', (m.load==0).mean(), 'low volt', (m.voltage_kv<8).mean())
print(m[m.voltage_kv<8].voltage_kv.describe())
print('zero load & volt', pd.crosstab(m.load==0, m.voltage_kv<8))
print(m.voltage_kv.isna().sum(), m.load.isna().sum())
