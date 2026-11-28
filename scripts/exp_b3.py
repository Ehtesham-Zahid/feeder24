"""Demand: blend weights, 2 noise draws, third diverse model. 2 time folds, forecast-noised validation."""
import copy, time, numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from src.data import load_folder
from src import config as C
from src.features import build_demand_features, demand_feature_cols, forecast_noise_weather, forecast_view
from src.models import tuned_params
T0=time.time(); P=tuned_params('demand')
b=load_folder(C.TRAIN_DIR)
tg=b.hourly[['group','feeder_id','t','demand']].copy(); tg['date']=tg.t.dt.normalize(); tg['hour']=tg.t.dt.hour
tg=tg[tg.date>='2025-03-08'].reset_index(drop=True)
X=build_demand_features(b,tg)
def view(seed):
    bb=copy.copy(b); bb.weather=forecast_noise_weather(b.weather,seed=seed); return forecast_view(X,build_demand_features(bb,tg))
Xn0,Xn2,Xv=view(0),view(2),view(1)
cols=demand_feature_cols(X); y=tg.demand.values; ok=~np.isnan(y)
rmse=lambda p,t: float(np.sqrt(np.mean((p-t)**2)))
folds={'JulOct25':('2025-07-01','2025-10-31'),'AprJun26':('2026-04-01','2026-06-30')}
for fn,(s,e) in folds.items():
    s,e=pd.Timestamp(s),pd.Timestamp(e)
    va=((tg.date>=s)&(tg.date<=e)).values&ok
    tr=((tg.date<s-pd.Timedelta(days=8))|(tg.date>e+pd.Timedelta(days=8))).values&ok
    V=Xv[va]; yv=y[va]; cap=V.capacity_mw.values*1.6
    def fit(Xt, target, obj='regression'):
        return lgb.LGBMRegressor(**{**P,'objective':obj}).fit(Xt.loc[tr,cols], target)
    yr=np.clip(y[tr]/Xn0.loc[tr,'baseline'],0,4)
    m_ratio=fit(Xn0,yr); m_raw=fit(Xn0,y[tr])
    p_ratio=m_ratio.predict(V[cols])*V.baseline.values; p_raw=m_raw.predict(V[cols])
    # third model: residual vs last-week same hour (different inductive bias), huber loss
    lag=Xn0.loc[tr,'lag7'].fillna(Xn0.loc[tr,'baseline']).values
    m_res=fit(Xn0,y[tr]-lag,'huber'); p_res=m_res.predict(V[cols])+V.lag7.fillna(V.baseline).values
    out={'ratio':rmse(p_ratio,yv),'raw':rmse(p_raw,yv),'resid':rmse(p_res,yv)}
    for w in (0.3,0.4,0.5,0.6,0.7):
        out[f'blend{w}']=rmse(np.clip(w*p_ratio+(1-w)*p_raw,0,cap),yv)
    out['3way']=rmse(np.clip((p_ratio+p_raw+p_res)/3,0,cap),yv)
    # two noise draws stacked (2x data)
    X2=pd.concat([Xn0.loc[tr],Xn2.loc[tr]]); y2=np.concatenate([y[tr],y[tr]])
    m2r=lgb.LGBMRegressor(**P).fit(X2[cols],np.clip(y2/X2.baseline,0,4)); m2w=lgb.LGBMRegressor(**P).fit(X2[cols],y2)
    out['2noise_blend0.5']=rmse(np.clip(0.5*m2r.predict(V[cols])*V.baseline.values+0.5*m2w.predict(V[cols]),0,cap),yv)
    print(fn,{k:round(v,4) for k,v in out.items()},f'{time.time()-T0:.0f}s',flush=True)
