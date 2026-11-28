import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from src.data import load_folder
from src import config as C
from src.features import build_demand_features
tr=load_folder(C.TRAIN_DIR); te=load_folder(C.TEST_DIR)
# 1. complaints: train proxy vs test snapshot, and relation to previous-day trips
a=pd.read_csv(C.TRAIN_DIR/'task_a_labels.csv',parse_dates=['date'])
p=a[a.block==3][['feeder_id','date','complaints_24h']].copy(); p['date']+=pd.Timedelta('1D')
t=tr.trips.copy(); t['date']=t.trip_time.dt.normalize()+pd.Timedelta('1D')
tp=t.groupby(['feeder_id','date']).size().rename('trips_prev')
p=p.join(tp,on=['feeder_id','date']).fillna({'trips_prev':0})
print('TRAIN proxy mean', p.complaints_24h.mean().round(2), 'by prev-day trips', p.groupby(p.trips_prev.clip(upper=2)).complaints_24h.mean().round(2).to_dict())
ra=pd.read_csv(C.TEST_DIR/'task_a_rows.csv',parse_dates=['date']).drop_duplicates(['window_id','feeder_id'])
tt=te.trips.copy(); tt['date']=tt.trip_time.dt.normalize()+pd.Timedelta('1D')
tq=tt.groupby(['group','feeder_id','date']).size().rename('trips_prev')
ra=ra.join(tq,on=['window_id','feeder_id','date']).fillna({'trips_prev':0})
print('TEST snapshot mean', ra.complaints_24h.mean().round(2), 'by prev-day trips', ra.groupby(ra.trips_prev.clip(upper=2)).complaints_24h.mean().round(2).to_dict())
# same-day archive for comparison
a2=a.copy(); a2['day_trip']=a2.groupby(['feeder_id','date']).trip.transform('max')
print('TRAIN same-day archive by same-day trip', a2.groupby('day_trip').complaints_24h.mean().round(2).to_dict())
# 2. feature drift train vs test
tg=tr.hourly[['group','feeder_id','t']].copy(); tg['date']=tg.t.dt.normalize(); tg['hour']=tg.t.dt.hour
tg=tg[(tg.date>='2025-07-01')&(tg.date<='2025-10-31')].sample(60000,random_state=0)
Xtr=build_demand_features(tr,tg)
rb=pd.read_csv(C.TEST_DIR/'task_b_rows.csv').rename(columns={'window_id':'group'}); rb['date']=pd.to_datetime(rb.date)
Xte=build_demand_features(te,rb)
cols=['feeder_age_days','baseline','temp','temp_delta_h','tmean_delta','trend_ratio','n_clean_h','humidity','cap_util']
print(pd.DataFrame({'train_JulOct':Xtr[cols].mean(),'test':Xte[cols].mean(),'train_max':Xtr[cols].max(),'test_max':Xte[cols].max()}).round(2))
print('NaN share baseline-source test: prof_mean NaN', Xte.prof_mean.isna().mean().round(4), 'train', Xtr.prof_mean.isna().mean().round(4))
# 3. weather in test: forecast vs observed level shift check (forecast day vs previous observed day same hour)
w=te.weather.copy(); w['date']=w.t.dt.normalize(); w['hour']=w.t.dt.hour
f=w[w.source=='forecast']; o=w[w.source=='observed']
last=o.groupby('group').date.max()
o1=o[o.date==o.group.map(last)]
m=f.merge(o1[['group','hour','temp_c']],on=['group','hour'],suffixes=('_f','_o'))
d_test=(m.temp_c_f-m.temp_c_o)
wt=tr.weather.copy(); wt['date']=wt.t.dt.normalize(); wt['hour']=wt.t.dt.hour
pv=wt.pivot_table(index='date',columns='hour',values='temp_c')
d_tr=(pv-pv.shift(1)).stack()
print('day-to-day temp change: test(forecast - last obs) std', d_test.std().round(2), 'mean', d_test.mean().round(2), '| train(obs - prev obs) std', d_tr.std().round(2))
