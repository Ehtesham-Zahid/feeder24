import time, numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from src.data import load_folder
from src import config as C
from src.features import build_demand_features, demand_feature_cols
t0=time.time()
b=load_folder(C.TRAIN_DIR)
h=b.hourly
tg=h[['group','feeder_id','t','demand']].copy(); tg['date']=tg.t.dt.normalize(); tg['hour']=tg.t.dt.hour
tg=tg[tg.date>=pd.Timestamp('2025-03-08')].reset_index(drop=True)
X=build_demand_features(b,tg); print('feat time',time.time()-t0, X.shape)
X.to_parquet('/tmp/Xb.parquet'); tg.to_parquet('/tmp/tgb.parquet')
y=tg.demand; m=y.notna()
cols=demand_feature_cols(X)
def rmse(a,b): return float(np.sqrt(np.mean((a-b)**2)))
folds={'summer25':(pd.Timestamp('2025-07-01'),pd.Timestamp('2025-10-31')),'mayjun26':(pd.Timestamp('2026-05-01'),pd.Timestamp('2026-06-30'))}
for name,(a,z) in folds.items():
    va=(tg.date>=a)&(tg.date<=z)&m
    trn=m&((tg.date<a-pd.Timedelta(days=8))|(tg.date>z+pd.Timedelta(days=8)))
    yb=y[va]
    print(name,'baseline prof', rmse(X.baseline[va],yb), 'lag7', rmse(X.lag7[va].fillna(X.baseline[va]),yb))
    for tgt in ['ratio','raw']:
        yt = (y/X.baseline) if tgt=='ratio' else y
        mdl=lgb.LGBMRegressor(n_estimators=800,learning_rate=0.05,num_leaves=63,min_child_samples=50,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1)
        mdl.fit(X.loc[trn,cols],yt[trn])
        p=mdl.predict(X.loc[va,cols]); p = p*X.baseline[va] if tgt=='ratio' else p
        r2=1-np.sum((p-yb)**2)/np.sum((yb-yb.mean())**2)
        print(name,tgt,'rmse',rmse(p,yb),'r2',r2, time.time()-t0)
imp=pd.Series(mdl.feature_importances_,cols).sort_values(ascending=False); print(imp.head(20))
