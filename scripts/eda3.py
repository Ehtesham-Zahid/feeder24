import pandas as pd, numpy as np
D='data/'
m=pd.read_csv(D+'train/meter_readings.csv',parse_dates=['ts']).drop_duplicates(['feeder_id','ts'])
m.loc[m.load>50,'load']/=1000
m['t']=m.ts+pd.Timedelta(hours=5)
s=pd.read_csv(D+'train/shedding_log.csv'); print(s.head(), s.type.value_counts())
print('start minute dist', s.start_time.str[-2:].value_counts().head(), s.end_time.str[-2:].value_counts().head())
print('weird times', s[~s.start_time.str.match(r'^\d\d:\d\d$')].head())
s['st']=pd.to_datetime(s.date+' '+s.start_time,format='%d/%m/%Y %H:%M',errors='coerce')
s['en']=pd.to_datetime(s.date+' '+s.end_time,format='%d/%m/%Y %H:%M',errors='coerce')
print('parse fail',s.st.isna().sum(), 'en<st', (s.en<=s.st).sum()); print(s[s.en<=s.st].head())
print('dur h', ((s.en-s.st).dt.total_seconds()/3600).describe())
# monthly shedding dates range
print(s.st.min(), s.st.max())
# mark hours fully covered by shedding
rows=[]
for r in s.dropna().itertuples():
    h=r.st.floor('h')
    while h<r.en:
        ov=(min(r.en,h+pd.Timedelta('1h'))-max(r.st,h)).total_seconds()/3600
        rows.append((r.feeder_id,h,ov)); h+=pd.Timedelta('1h')
sh=pd.DataFrame(rows,columns=['feeder_id','t','off']).groupby(['feeder_id','t']).off.sum().clip(upper=1).reset_index()
x=m.merge(sh,on=['feeder_id','t'],how='left').fillna({'off':0})
x['zero']=x.load==0
print(pd.crosstab(pd.cut(x.off,[-0.1,0,0.49,0.99,1]),x.zero))
# trips
tr=pd.read_csv(D+'train/trip_log.csv',parse_dates=['trip_time','restored_time'])
print('trip dur min',((tr.restored_time-tr.trip_time).dt.total_seconds()/60).describe())
print('bad trips', (tr.restored_time<=tr.trip_time).sum(), tr.restored_time.isna().sum())
# zeros not explained by shedding
z=x[x.zero&(x.off==0)]; print('unexplained zeros',len(z))
# is shed hour load zero or scaled? ratio vs same-hour previous day
x=x.sort_values(['feeder_id','t']); x['prev']=x.groupby('feeder_id').load.shift(24)
print('partial ratio', x[(x.off>0.4)&(x.off<0.6)].eval('load/prev').describe())
x.to_parquet('/tmp/x_eda.parquet')
