import pandas as pd, numpy as np
D='data/'
a=pd.read_csv(D+'train/task_a_labels.csv',parse_dates=['date'])
print(a.groupby('trip').complaints_24h.describe())
a=a.sort_values(['feeder_id','date','block'])
a['c_prev']=a.groupby(['feeder_id','block']).complaints_24h.shift(1)
from sklearn.metrics import roc_auc_score
print('AUC complaints same', roc_auc_score(a.trip,a.complaints_24h))
b=a.dropna(); print('AUC complaints prev day', roc_auc_score(b.trip,b.c_prev))
# complaints constant across blocks of a day?
print('nunique per feeder-day', a.groupby(['feeder_id','date']).complaints_24h.nunique().value_counts().head())
# trip next-day relation: trips previous day
day=a.groupby(['feeder_id','date']).trip.max().reset_index()
print(day.groupby('feeder_id').trip.mean().describe())
t=pd.read_csv(D+'test/task_a_rows.csv'); print(t.complaints_24h.describe()); print(a.complaints_24h.describe())
print(t.groupby('window_id').date.first())
w=pd.read_csv(D+'train/weather.csv'); print(w.isna().sum()); print(w.describe().T)
tw=pd.read_csv(D+'test/weather.csv'); print(tw.groupby(['window_id','source']).size().unstack().head())
ss=pd.read_csv(D+'test/station_supply.csv'); print(ss.groupby('grid_station').available_mw.describe())
f=pd.read_csv(D+'feeders.csv'); print(f.groupby('grid_station').agg(n=('feeder_id','size'),crit=('critical','sum'),cap=('capacity_mw','sum')))
tm=pd.read_csv(D+'test/meter_readings.csv',parse_dates=['ts']); print(tm.groupby('window_id').ts.agg(['min','max']))
print('test dups', tm.duplicated(['window_id','feeder_id','ts']).sum(), 'test zeros', (tm.load==0).mean())
cal=pd.read_csv(D+'calendar.csv'); print(cal.date.min(), cal.date.max(), cal.is_holiday.sum(), cal.ramadan.sum())
