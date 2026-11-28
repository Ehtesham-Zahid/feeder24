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
GRID=[(0.10,0.25),(0.12,0.25),(0.10,0.1),(0.12,0.1),(0.14,0.25),(0.14,0.1)]
def solve(job):
    P,T,S,w,cr=job
    return {g: replay_station_day(T,plan_station_day(P,S,w,cr,g[0],time_limit=2.0,buffer_penalty=g[1]),S,w,cr)['total'] for g in GRID}
for seed in (11,23):
    res=Parallel(n_jobs=-1)(delayed(solve)(j) for j in build(seed))
    tot={g:sum(r[g] for r in res) for g in GRID}
    print(f"seed {seed}: "+"  ".join(f"m{g[0]}/bp{g[1]}:{v:.0f}" for g,v in tot.items())+f" ({time.time()-T0:.0f}s)",flush=True)
