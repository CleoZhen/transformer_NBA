"""Exp12: train-only rolling comparisons, then fixed validation predictions."""
from review import data,attach,metrics,N,OUT,R,np,pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

DEST=R/'exp12_schedule'
BASE=['elo_diff','rest_days','opp_rest_days','games7','opp_games7','b2b','opp_b2b']
SETS={'schedule':BASE,'net':BASE+['net'],'adjusted':BASE+['net','strength','venue']}


def features(g,d):
    d=d.copy()
    d['net']=d.off_rating-d.def_rating
    d['strength']=d.opp_elo_pre-1500
    d['venue']=d.is_home
    cols=['net','strength','venue']
    for col in cols:
        # Shrink toward league neutral with ten prior games. Current game is excluded.
        d[col]=d.groupby(['team_id','season'])[col].transform(
            lambda s:s.shift().fillna(0).cumsum())/(10+d.prior)
    t=attach(g,d,cols)
    for col in cols:
        t[col]=t['h_'+col]-t['a_'+col]
    for col in ['rest_days','opp_rest_days']:
        t[col]=t[col].clip(upper=7).fillna(2)
    assert np.isfinite(t[SETS['adjusted']]).all().all()
    return t


def fit(train,val,cols):
    assert train.game_date.max()<val.game_date.min()
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500))
    model.fit(train[cols],train.win)
    return model.predict_proba(val[cols])[:,1],model


def main():
    g,d=data()
    t=features(g,d)
    train,val=t.iloc[:N],t.iloc[N:]
    DEST.mkdir(exist_ok=True)
    folds=[]
    for year in sorted(train.season.unique())[-5:]:
        v=train[train.season==year]
        for name,cols in SETS.items():
            p,_=fit(train[train.season<year],v,cols)
            folds.append(dict(year=year,model=name,n=len(v),**metrics(v.win,p)))
    f=pd.DataFrame(folds)
    f.to_csv(DEST/'rolling.csv',index=False)
    print(f.pivot(index='year',columns='model',values='log_loss'))
    print(f.groupby('model')[['accuracy','auc','log_loss']].mean())
    if '--rolling' in __import__('sys').argv:
        return
    saved=pd.read_csv(OUT/'games.csv',dtype={'game_id':str})
    assert saved.game_id.tolist()==val.game_id.tolist()
    y=val.win.to_numpy()
    close=val.elo_diff.abs().to_numpy()<=50
    probs={'exp04_mean':saved.exp04_transformer.to_numpy(),'exp08_mean':saved.exp08_recency.to_numpy()}
    params=[]
    for name,cols in SETS.items():
        probs[name],m=fit(train,val,cols)
        for col,mean,scale,coef in zip(cols,m[0].mean_,m[0].scale_,m[1].coef_[0]):
            params.append(dict(model=name,feature=col,mean=mean,scale=scale,coef=coef,intercept=m[1].intercept_[0]))
    # Identical 50/50 blends isolate the incremental value of schedule adjustment.
    for name in SETS:
        probs['blend_'+name]=(probs['exp08_mean']+probs[name])/2
    rows=[]
    for label,keep in [('all',np.ones(len(y),bool)),('close',close)]:
        for name,p in probs.items():
            rows.append(dict(group=label,model=name,n=keep.sum(),**metrics(y[keep],p[keep])))
    pd.DataFrame(params).to_csv(DEST/'coefficients.csv',index=False)
    pd.DataFrame(dict(game_id=val.game_id.to_numpy(),actual=y,close=close,**probs)).to_csv(DEST/'predictions.csv',index=False)
    scores=pd.DataFrame(rows)
    scores.to_csv(DEST/'metrics.csv',index=False)
    print(scores.round(5).to_string(index=False))


if __name__=='__main__':
    main()

