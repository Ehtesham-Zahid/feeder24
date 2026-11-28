import pandas as pd, numpy as np, time
from src.planner import plan_station_day
from src.simulator import replay_station_day
f=pd.read_csv('data/feeders.csv').set_index('feeder_id')
b=pd.read_csv('data/test/task_b_rows.csv').merge(pd.read_csv('outputs/submission_b.csv'),on='row_id')
b['st']=b.feeder_id.map(f.grid_station)
sup=pd.read_csv('data/test/station_supply.csv')
rng=np.random.default_rng(1)
tot={1:0,3:0}; tt={1:0,3:0}
for (wid,st) in [(0,'GS2'),(0,'GS1'),(3,'GS3'),(7,'GS4'),(12,'GS2'),(14,'GS5')]:
    x=b[(b.window_id==wid)&(b.st==st)]
    P=x.pivot(index='feeder_id',columns='hour',values='demand_mw')
    S=sup[(sup.window_id==wid)&(sup.grid_station==st)].sort_values('hour').available_mw.values
    fids=P.index; w=f.loc[fids,'priority_weight'].values; cr=f.loc[fids,'critical'].values
    sims=[np.clip(P.values*(1+0.05*rng.standard_normal()+0.1*rng.standard_normal(P.shape)),0,None) for _ in range(60)]
    for tl in [1,3]:
        t=time.time(); X=plan_station_day(P.values,S,w,cr,0.06,time_limit=tl); el=time.time()-t
        r=replay_station_day(P.values,X,S,w,cr); e=np.mean([replay_station_day(T,X,S,w,cr)['total'] for T in sims])
        tot[tl]+=e; tt[tl]+=el
        print(wid,st,tl,round(el,2),'point',round(r['total'],1),'pen',r['daily_penalty']+r['consecutive_penalty'],'ov',r['overload_hours'],'expected',round(e,1))
print(tot,tt)
