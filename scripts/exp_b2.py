"""Demand-model experiments, time-based folds, scored on clean AND forecast-noised target weather."""
import time, copy, numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from src.data import load_folder
from src import config as C
from src.features import build_demand_features, demand_feature_cols
T0=time.time()
b=load_folder(C.TRAIN_DIR)
tg=b.hourly[['group','feeder_id','t','demand']].copy(); tg['date']=tg.t.dt.normalize(); tg['hour']=tg.t.dt.hour
tg=tg[tg.date>='2025-03-08'].reset_index(drop=True)
X=build_demand_features(b,tg)
# forecast-noised copy of the weather (target-day columns only are taken from it)
rng=np.random.default_rng(0)
bn=copy.copy(b); w=b.weather.copy()
day=w.t.dt.normalize(); bias=pd.Series(rng.normal(0,0.8,day.nunique()),index=day.unique())
w['temp_c']=w.temp_c+day.map(bias).values+rng.normal(0,1.2,len(w))
w['humidity']=(w.humidity+rng.normal(0,5,len(w))).clip(5,100)
bn.weather=w
Xn=build_demand_features(bn,tg)
TCOLS=['temp','temp_prev_h','temp_prev2_h','temp_3h','humidity','heat_index','cdd','hdd','tmax_today','tmean_today']
def noisy(Xc):
    Z=Xc.copy()
    for c in TCOLS: Z[c]=Xn[c]
    Z['temp_delta_h']=Z.temp-Z.temp_hist_h
    Z['temp_delta_lag1']=Z.temp-(Xc.temp-Xc.temp_delta_lag1)
    Z['tmean_delta']=Z.tmean_today-(Xc.tmean_today-Xc.tmean_delta)
    return Z
XN=noisy(X)
# static per-feeder temperature sensitivity (from training data only)
d=b.hourly.assign(date=b.hourly.t.dt.normalize()).groupby(['feeder_id','date']).demand.mean().reset_index()
wd=b.weather.assign(date=b.weather.t.dt.normalize()).groupby('date').temp_c.mean()
d['temp']=d.date.map(wd); d=d.dropna()
sens=d.groupby('feeder_id').apply(lambda g: np.polyfit(g.temp,g.demand/g.demand.mean(),1)[0])
print('feature build',round(time.time()-T0,1))
y=tg.demand; ok=y.notna().values
folds={'JulOct25':('2025-07-01','2025-10-31'),'AprJun26':('2026-04-01','2026-06-30')}
P=dict(n_estimators=900,learning_rate=0.045,num_leaves=63,min_child_samples=50,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,reg_lambda=1.0,verbose=-1)
def fitpred(Xtr,ytr,Xva,cols,params,ratio=True,raw=True):
    ps=[]
    if ratio:
        m=lgb.LGBMRegressor(**params).fit(Xtr[cols],(ytr/Xtr.baseline).clip(0,4)); ps.append(m.predict(Xva[cols])*Xva.baseline.values)
    if raw:
        m=lgb.LGBMRegressor(**params).fit(Xtr[cols],ytr); ps.append(m.predict(Xva[cols]))
    return np.clip(np.mean(ps,0),0,Xva.capacity_mw.values*1.6)
def addsens(Z):
    Z=Z.copy(); Z['temp_sens']=Z.index.map(lambda i: 0) ; return Z
X['temp_sens']=tg.feeder_id.map(sens).values; XN['temp_sens']=X['temp_sens']
for Z in (X,XN):
    Z['sens_x_delta']=Z.temp_sens*Z.temp_delta_h; Z['sens_x_cdd']=Z.temp_sens*Z.cdd
base_cols=[c for c in demand_feature_cols(X) if c not in ('temp_sens','sens_x_delta','sens_x_cdd')]
no_age=[c for c in base_cols if c!='feeder_age_days']
variants={
 'V0 current':(base_cols,P,'clean'),
 'V1 drop age':(no_age,P,'clean'),
 'V2 drop age + temp sensitivity':(no_age+['temp_sens','sens_x_delta','sens_x_cdd'],P,'clean'),
 'V3 V1 + noise-aug train':(no_age,P,'noisy'),
 'V4 V1 + slower lr/more trees':(no_age,{**P,'n_estimators':1600,'learning_rate':0.025},'clean'),
}
rmse=lambda p,t: float(np.sqrt(np.mean((p-t)**2)))
res=[]
for name,(cols,params,trainw) in variants.items():
    row={'variant':name}
    for fn,(s,e) in folds.items():
        s,e=pd.Timestamp(s),pd.Timestamp(e)
        va=((tg.date>=s)&(tg.date<=e)).values&ok
        tr=((tg.date<s-pd.Timedelta(days=8))|(tg.date>e+pd.Timedelta(days=8))).values&ok
        Xtr=(XN if trainw=='noisy' else X)[tr]
        # one model fit, scored on clean and on forecast-noised validation weather
        ps=[]
        m1=lgb.LGBMRegressor(**params).fit(Xtr[cols],(y[tr]/Xtr.baseline).clip(0,4))
        m2=lgb.LGBMRegressor(**params).fit(Xtr[cols],y[tr])
        for Xv,tag in [(X[va],'clean'),(XN[va],'fcst')]:
            p=np.clip(0.5*m1.predict(Xv[cols])*Xv.baseline.values+0.5*m2.predict(Xv[cols]),0,Xv.capacity_mw.values*1.6)
            row[f'{fn}_{tag}']=round(rmse(p,y[va].values),4)
    res.append(row); print(row, round(time.time()-T0)); 
pd.DataFrame(res).to_csv('reports/exp_demand.csv',index=False)
