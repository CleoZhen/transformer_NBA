"""Audit Exp16/17 probabilities and pair all comparisons within season and seed."""
from review import metrics, R, pd, np
root=R/'exp16'
for stage,n in [('screen',10),('confirm',36)]:
    t=pd.read_csv(root/(stage+'.csv'))
    assert len(t)==n and not t.duplicated(['year','seed','model']).any()
    ids={}
    for r in t.itertuples():
        path=root/stage/str(r.year)/str(r.seed)/r.model
        p=pd.read_csv(path/'predictions.csv',dtype={'game_id':str})
        assert len(p)==r.n and p.game_id.is_unique
        key=p[['game_id','win']]
        assert key.equals(ids.setdefault(r.year,key))
        for k,v in metrics(p.win,p.p_home).items():
            np.testing.assert_allclose(v,getattr(r,k),atol=1e-7)
        logs=pd.read_csv(path/'epochs.csv')
        assert logs.stop.idxmin()+1==r.epoch
    print(stage,len(t),'passed')
rows=[]
for left,right in [('selected','base'),('selected','lstm'),('time','selected'),('season','selected'),('full','selected'),('full','base'),('full','lstm')]:
    def sub(k):
        return t[t.model==k].set_index(['year','seed'])[['correct','accuracy','auc','log_loss']]
    delta=sub(left)-sub(right)
    print(left,right,delta.correct.tolist(),int((delta.log_loss<0).sum()))
    rows.append(delta.assign(model=left,reference=right))
pd.concat(rows).to_csv(root/'paired.csv')
