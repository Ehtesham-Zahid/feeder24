import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score
from src.data import load_folder
from src import config as C
b=load_folder(C.TRAIN_DIR)
a=pd.read_csv(C.TRAIN_DIR/'task_a_labels.csv',parse_dates=['date'])
h=b.hourly.copy(); h['date']=h.t.dt.normalize(); h['block']=h.t.dt.hour//6
# use load before trip: max load in block (real)
g=h.groupby(['feeder_id','date','block']).agg(lmax=('load','max'),dmax=('demand','max'))
a=a.join(g,on=['feeder_id','date','block'])
cap=a.feeder_id.map(b.feeders.set_index('feeder_id').capacity_mw)
a['u']=a.lmax/cap; a['ud']=a.dmax/cap
x=a.dropna(subset=['u'])
print('AUC real block load util',roc_auc_score(x.trip,x.u))
x=a.dropna(subset=['ud']); print('AUC clean demand util', roc_auc_score(x.trip,x.ud))
tr=b.trips; tr['date']=tr.trip_time.dt.normalize(); tr['block']=tr.trip_time.dt.hour//6
o=tr[tr.cause=='overload'][['feeder_id','date','block']].drop_duplicates().assign(ov=1)
a=a.merge(o,on=['feeder_id','date','block'],how='left').fillna({'ov':0})
x=a.dropna(subset=['u']); print('AUC util vs overload trips',roc_auc_score(x.ov,x.u))
print(x.groupby(pd.cut(x.u,[0,.3,.4,.5,.6,.7,.8,1,2])).agg(trip=('trip','mean'),ov=('ov','mean'),n=('trip','size')))
