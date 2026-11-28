import time, numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score, f1_score
from src.data import load_folder
from src import config as C
from src.features import build_trip_features, trip_feature_cols, feeder_trip_rates
t0=time.time()
b=load_folder(C.TRAIN_DIR)
a=pd.read_csv(C.TRAIN_DIR/'task_a_labels.csv',parse_dates=['date'])
p=a[a.block==3][['feeder_id','date','complaints_24h']].copy(); p['date']+=pd.Timedelta('1D')
a=a.merge(p.rename(columns={'complaints_24h':'complaints_snapshot'}),on=['feeder_id','date'],how='left')
a['group']=C.TRAIN_GROUP
a=a[a.date>=pd.Timestamp('2025-03-08')].reset_index(drop=True)
X=build_trip_features(b,a); print('feat',time.time()-t0,X.shape)
folds={'summer25':(pd.Timestamp('2025-07-01'),pd.Timestamp('2025-10-31')),'mayjun26':(pd.Timestamp('2026-05-01'),pd.Timestamp('2026-06-30'))}
for name,(s,z) in folds.items():
    va=(a.date>=s)&(a.date<=z); trn=(a.date<s-pd.Timedelta(days=8))|(a.date>z+pd.Timedelta(days=8))
    rates=feeder_trip_rates(a[trn])
    Xr=build_trip_features(b,a,feeder_rates=rates)
    cols=trip_feature_cols(Xr)
    for params in [dict(n_estimators=400,learning_rate=0.03,num_leaves=15,min_child_samples=100,subsample=0.8,subsample_freq=1,colsample_bytree=0.7,reg_lambda=5)]:
        mdl=lgb.LGBMClassifier(verbose=-1,**params).fit(Xr.loc[trn,cols],a.trip[trn])
        pp=mdl.predict_proba(Xr.loc[va,cols])[:,1]
        yv=a.trip[va]
        ths=np.linspace(0.03,0.5,48); f1s=[f1_score(yv,pp>t) for t in ths]
        print(name,'AUC',roc_auc_score(yv,pp),'bestF1',max(f1s),'th',ths[int(np.argmax(f1s))], 'base rate auc', roc_auc_score(yv,Xr.loc[va,'feeder_trip_rate']))
imp=pd.Series(mdl.booster_.feature_importance('gain'),cols).sort_values(ascending=False); print((imp/imp.sum()).head(25).round(3))
