"""Trip-model experiments: 4 time folds (8-day purge), OOF ROC-AUC and F1 at a cut-off chosen on OOF."""
import time, numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score, f1_score
from src.data import load_folder
from src import config as C
from src.features import build_trip_features, trip_feature_cols, feeder_trip_rates
from src.train import make_folds
T0=time.time()
b=load_folder(C.TRAIN_DIR)
a=pd.read_csv(C.TRAIN_DIR/'task_a_labels.csv',parse_dates=['date'])
p=a[a.block==3][['feeder_id','date','complaints_24h']].copy(); p['date']+=pd.Timedelta('1D')
a=a.merge(p.rename(columns={'complaints_24h':'complaints_snapshot'}),on=['feeder_id','date'],how='left'); a['group']=C.TRAIN_GROUP
a=a[a.date>='2025-03-08'].reset_index(drop=True)
oof=pd.read_parquet('reports/oof_demand.parquet')
dpred=oof.assign(demand_mw=oof.oof).drop(columns=['demand','oof'])
dpred['demand_mw']=dpred.demand_mw.fillna(dpred.groupby(['feeder_id','hour']).demand_mw.transform('median'))
folds=make_folds(a.date)
Xs=[]
for tr,va in folds:
    Xs.append(build_trip_features(b,a,feeder_rates=feeder_trip_rates(a[tr]),demand_pred=dpred))
y=a.trip.values
P=dict(n_estimators=450,learning_rate=0.03,num_leaves=15,min_child_samples=100,subsample=0.8,subsample_freq=1,colsample_bytree=0.7,reg_lambda=5.0,verbose=-1)
def run(name, colfn, params=P, extra=None, seeds=(0,)):
    o=np.zeros(len(a))
    for (tr,va),X in zip(folds,Xs):
        X=X.copy()
        if extra: X=extra(X)
        cols=colfn(X)
        ps=[]
        for s in seeds:
            m=lgb.LGBMClassifier(**{**params,'random_state':s}).fit(X.loc[tr,cols],y[tr])
            ps.append(m.predict_proba(X.loc[va,cols])[:,1])
        o[va]=np.mean(ps,0)
    ths=np.arange(0.04,0.5,0.005); f=[f1_score(y,o>=t) for t in ths]
    print(f"{name:45s} AUC {roc_auc_score(y,o):.4f}  bestF1 {max(f):.4f} @ {ths[int(np.argmax(f))]:.3f}  ({time.time()-T0:.0f}s)", flush=True)
    return o
base=lambda X: trip_feature_cols(X)
noage=lambda X: [c for c in trip_feature_cols(X) if c!='feeder_age_days']
def add_fid(X):
    X['feeder_cat']=X['feeder_num'].astype('category'); return X
def add_more(X):
    X['tr7_x_rate']=X.tr7*X.feeder_trip_rate
    X['complaints_x_tr1']=X.complaints*(1+X.tr1)
    X['util_x_temp']=X.pred_blk_max_util*X.blk_temp_c_max
    X['wind_x_age']=X.blk_wind_kmh_max*X.transformer_age
    X['recent_trip_blk_share']=X.tr7_blk/(X.tr7+1)
    return X
run('A2 drop age + feeder categorical', noage, extra=add_fid)
run('A3 drop age + interactions', noage, extra=add_more)
run('A4 drop age, 800 trees lr .02 leaves 15', noage, {**P,'n_estimators':800,'learning_rate':0.02})
run('A5 drop age, leaves 31 min_child 200', noage, {**P,'num_leaves':31,'min_child_samples':200})
run('A6 drop age, 3-seed bag', noage, seeds=(0,1,2))
