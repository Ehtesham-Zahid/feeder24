"""Fixed safety margin vs adaptive (per station-day, chosen by Monte-Carlo on the error model).
Validation days are drawn with a DIFFERENT seed from the margin-tuning days."""
import json, time, numpy as np, pandas as pd, warnings, joblib; warnings.filterwarnings('ignore')
from joblib import Parallel, delayed
from src import config as C
from src.data import load_folder
from src.features import build_demand_features
from src.planner import plan_station_day
from src.simulator import replay_station_day
from src.train import SEASON
T0=time.time()
meta=json.load(open('models/meta.json')); SS,SF=meta['sigma_station'],meta['sigma_feeder']
b=load_folder(C.TRAIN_DIR); f=b.feeders.set_index('feeder_id')
tg=pd.read_parquet('reports/oof_demand.parquet')
dm=joblib.load('models/demand_model.joblib')
tb=load_folder(C.TEST_DIR)
rb=pd.read_csv(C.TEST_DIR/'task_b_rows.csv').rename(columns={'window_id':'group'}); rb['date']=pd.to_datetime(rb.date)
rb['demand_mw']=dm.predict(build_demand_features(tb,rb)); rb['grid_station']=rb.feeder_id.map(f.grid_station)
ss=pd.read_csv(C.TEST_DIR/'station_supply.csv').rename(columns={'window_id':'group'}); ss['date']=pd.to_datetime(ss.date)
agg=rb.groupby(['group','grid_station','date','hour']).demand_mw.sum().reset_index().merge(ss,on=['group','grid_station','date','hour'])
agg['ratio']=agg.available_mw/agg.demand_mw
profiles=[g.sort_values('hour').ratio.values for _,g in agg.groupby(['group','grid_station'])]
def build(seed,n_days=36):
    rng=np.random.default_rng(seed)
    v=tg[(tg.date>=SEASON[0])&(tg.date<=SEASON[1])].copy()
    days=rng.choice(v.date.unique(),size=n_days,replace=False); v=v[v.date.isin(days)].copy()
    v['pred']=v.oof.fillna(v.demand); v=v.dropna(subset=['pred']); v['truth']=v.demand.fillna(v.pred)
    v['st']=v.feeder_id.map(f.grid_station); v=v[v.date>=v.feeder_id.map(f.commissioned)]
    jobs=[]
    for (d,s),part in v.groupby(['date','st']):
        fids=sorted(part.feeder_id.unique())
        P=part.pivot(index='feeder_id',columns='hour',values='pred').reindex(index=fids,columns=range(24)).fillna(0).values
        T=part.pivot(index='feeder_id',columns='hour',values='truth').reindex(index=fids,columns=range(24)).fillna(0).values
        S=P.sum(0)*profiles[rng.integers(len(profiles))]
        jobs.append((P,T,S,f.loc[fids,'priority_weight'].values,f.loc[fids,'critical'].values))
    return jobs
MS=[0.03,0.05,0.08,0.11,0.15,0.20]
def solve(job,seed):
    P,T,S,w,cr=job
    rng=np.random.default_rng(seed)
    sims=[np.clip(P*(1+SS*rng.standard_normal()+SF*rng.standard_normal(P.shape)),0,None) for _ in range(80)]
    out={}
    for m in MS:
        X=plan_station_day(P,S,w,cr,m,time_limit=2.0)
        exp=np.mean([replay_station_day(Z,X,S,w,cr)['total'] for Z in sims])
        out[m]=(exp, replay_station_day(T,X,S,w,cr)['total'])
    none=replay_station_day(T,np.zeros_like(P),S,w,cr)['total']
    return out,none
for seed in (11,23):
    jobs=build(seed)
    res=Parallel(n_jobs=-1)(delayed(solve)(j,i) for i,j in enumerate(jobs))
    fixed={m:sum(r[0][m][1] for r in res) for m in MS}
    adapt=sum(r[0][min(r[0],key=lambda m:r[0][m][0])][1] for r in res)
    none=sum(r[1] for r in res)
    picks=pd.Series([min(r[0],key=lambda m:r[0][m][0]) for r in res]).value_counts().sort_index().to_dict()
    print(f"seed {seed}: no-plan {none:.0f} | fixed: "+", ".join(f"{m}:{c:.0f}" for m,c in fixed.items())+f" | ADAPTIVE {adapt:.0f} | picks {picks} ({time.time()-T0:.0f}s)",flush=True)
