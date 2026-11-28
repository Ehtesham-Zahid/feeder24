"""Trip: tuned LGBM (3-seed) vs blend with logistic regression. 4 purged time folds."""
import time, numpy as np, pandas as pd, lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import rankdata
from src.data import load_folder
from src import config as C
from src.features import build_trip_features, trip_feature_cols, feeder_trip_rates
from src.models import tuned_params
from src.train import make_folds
T0=time.time(); P=tuned_params('trip')
b=load_folder(C.TRAIN_DIR)
a=pd.read_csv(C.TRAIN_DIR/'task_a_labels.csv',parse_dates=['date'])
p=a[a.block==3][['feeder_id','date','complaints_24h']].copy(); p['date']+=pd.Timedelta('1D')
a=a.merge(p.rename(columns={'complaints_24h':'complaints_snapshot'}),on=['feeder_id','date'],how='left'); a['group']=C.TRAIN_GROUP
a=a[a.date>='2025-03-08'].reset_index(drop=True)
oof=pd.read_parquet('reports/oof_demand.parquet'); dpred=oof.assign(demand_mw=oof.oof).drop(columns=['demand','oof'])
dpred['demand_mw']=dpred.demand_mw.fillna(dpred.groupby(['feeder_id','hour']).demand_mw.transform('median'))
y=a.trip.values; o_l=np.zeros(len(a)); o_r=np.zeros(len(a))
for tr,va in make_folds(a.date):
    X=build_trip_features(b,a,feeder_rates=feeder_trip_rates(a[tr]),demand_pred=dpred); cols=trip_feature_cols(X)
    o_l[va]=np.mean([lgb.LGBMClassifier(**{**P,'random_state':s}).fit(X.loc[tr,cols],y[tr]).predict_proba(X.loc[va,cols])[:,1] for s in (0,1,2)],0)
    Xf=X[cols].fillna(X[cols].median())
    lr=make_pipeline(StandardScaler(),LogisticRegression(C=0.05,max_iter=2000)).fit(Xf[tr],y[tr]); o_r[va]=lr.predict_proba(Xf[va])[:,1]
def rep(n,o):
    ths=np.arange(0.04,0.5,0.005); f=[f1_score(y,o>=t) for t in ths]; print(f"{n:22s} AUC {roc_auc_score(y,o):.4f} bestF1 {max(f):.4f}",flush=True)
rep('lgbm (current)',o_l); rep('logistic',o_r)
for w in (0.1,0.2,0.3):
    rep(f'blend prob w={w}',(1-w)*o_l+w*o_r)
