"""Exp2. Rolling box-score means and XGBoost, development seasons only."""
from pathlib import Path
from datetime import datetime, timezone
import json, hashlib, platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, log_loss, confusion_matrix
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/processed'
OUT = ROOT / 'results/exp02_xgboost'
CONFIG = ROOT / 'configs/features.json'
ELO = ROOT / 'results/exp01_elo/predictions.csv'
WINDOW = 20
N = 15428 + 1230


def samples():
    cfg = json.loads(CONFIG.read_text())
    hist, now = cfg['selected_history'], cfg['selected_current']
    def read(name, n=N):
        return pd.read_csv(DATA/name, nrows=n, dtype={'game_id':str})
    d = read('team_features.csv', 2*N)
    games = read('pregame.csv').merge(read('labels.csv'), on='game_id', validate='1:1')
    assert games.split.tolist() == ['train']*15428 + ['validation']*1230
    assert set(d.game_id)==set(games.game_id) and d.groupby('game_id').size().eq(2).all()
    assert not d.duplicated(['season','team_id','game_date']).any()
    d = d.sort_values(['season','team_id','game_date']).reset_index(drop=True)
    group = d.groupby(['season','team_id'],sort=False)
    # Within each team-season, shift once before rolling, including for the opponent.
    means = group[hist].transform(lambda x:x.shift().rolling(WINDOW,min_periods=1).mean())
    assert means.isna().all(axis=1).equals(group.cumcount().eq(0))
    means.index = pd.MultiIndex.from_frame(d[['game_id','team_id']])
    for side, key in [('home_', 'team_id'),('away_', 'opponent_id')]:
        games = games.join(means.add_prefix(side),on=['game_id',key],validate='1:1')
    cols = [s+c for s in ['home_','away_'] for c in hist]+now
    assert len(cols)==37 and not np.isinf(games[cols]).any().any()
    assert games.iloc[:15428].game_date.max()<games.iloc[15428:].game_date.min()
    return games,cols


def main():
    games,cols = samples()
    train = games.split.eq('train')
    X,y = games[cols],games.win
    val = games.loc[~train]
    ref = pd.read_csv(ELO,dtype={'game_id':str}).set_index('game_id').loc[val.game_id]
    assert np.array_equal(ref.actual,val.win) and np.array_equal(ref.home_id,val.team_id)
    assert np.array_equal(ref.away_id,val.opponent_id)
    params = dict(n_estimators=300,max_depth=4,learning_rate=0.05,random_state=42,
                  n_jobs=4,tree_method='hist',objective='binary:logistic',
                  eval_metric='logloss',early_stopping_rounds=30)
    model = xgb.XGBClassifier(**params)
    model.fit(X[train],y[train],eval_set=[(X[train],y[train]),(X[~train],y[~train])],verbose=False)
    prob = model.predict_proba(X[~train])[:,1].astype(float)
    pred = (prob>=0.5).astype(int)
    actual = val.win.to_numpy()
    metrics = dict(model='XGBoost',split='validation',n=len(val),correct=int(sum(pred==actual)),
                   accuracy=accuracy_score(actual,pred),f1=f1_score(actual,pred),
                   auc=roc_auc_score(actual,prob),log_loss=log_loss(actual,prob))
    OUT.mkdir(exist_ok=True,parents=True)
    model.save_model(OUT/'model.ubj')
    restored = xgb.XGBClassifier()
    restored.load_model(OUT/'model.ubj')
    np.testing.assert_allclose(restored.predict_proba(X[~train])[:,1],prob)
    pd.DataFrame(model.evals_result()).apply(lambda c:c).to_json(OUT/'eval.json')
    log = pd.DataFrame({k:v['logloss'] for k,v in model.evals_result().items()})
    log.columns=['train_logloss','validation_logloss']
    log.index+=1
    log.to_csv(OUT/'rounds.csv',index_label='round')
    assert abs(log.validation_logloss.min()-metrics['log_loss'])<1e-6
    res = val[['game_id','game_date','team_id','opponent_id']].copy()
    res.columns=['game_id','date','home_id','away_id']
    res = res.assign(p_home=prob,prediction=pred,actual=actual,correct=(pred==actual).astype(int))
    res.to_csv(OUT/'predictions.csv',index=False)
    pd.DataFrame([metrics]).to_csv(OUT/'metrics.csv',index=False)
    record=dict(utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),
        versions=[xgb.__version__,pd.__version__,np.__version__,sklearn.__version__],
        params=params,window=WINDOW,features=cols,train_n=int(train.sum()),test_n=0,
        best_round=model.best_iteration+1,rounds=len(log),threshold=0.5,
        hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
            [Path(__file__),CONFIG,ELO,OUT/'model.ubj',OUT/'predictions.csv']},
        sample_sha256=hashlib.sha256(games[['game_id','win']+cols].to_csv(index=False).encode()).hexdigest(),
        confusion_matrix=confusion_matrix(actual,pred).tolist(),metrics=metrics)
    with (OUT/'runs.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(record)+'\n')
    print(metrics,record['confusion_matrix'],model.best_iteration+1,len(log),flush=True)

if __name__=='__main__':
    main()
