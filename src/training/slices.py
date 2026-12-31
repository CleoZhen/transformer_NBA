from review import R,metrics,pd,np
root=R/'final'
d=pd.read_csv(root/'test_predictions.csv')
assert d.game_id.is_unique and len(d)==2450
groups={'season':d.season,'b2b':d.b2b*2+d.opp_b2b,'min_rest':pd.cut(d[['rest_days','opp_rest_days']].min(axis=1,skipna=False),[-1,0,1,2,np.inf]),'history':pd.cut(d.prior,[-1,4,19,39,np.inf]),'form_shift':pd.cut(d['shift'],[-1,.1,.25,np.inf]),'elo_gap':pd.cut(abs(d.elo_diff),[-1,50,100,200,np.inf])}
rows=[]
for name,series in groups.items():
    for key,t in d.groupby(series.astype('string').fillna('NA')):
        for model in ['04','08','14B','15']:
            scores=pd.DataFrame([metrics(t.win,t[f'{model}_{s}']) for s in range(42,47)])
            rows.append(dict(group=name,category=key,model='Exp'+model,n=len(t),**scores.mean().to_dict()))
slices=pd.DataFrame(rows)
slices.to_csv(root/'slices.csv',index=False)
print(slices.head(8).round(4).to_string(index=False))
r=pd.read_csv(root/'test_runs.csv')
r=r[r.season=='all'].set_index(['model','seed'])[['accuracy','auc','log_loss']]
pairs=[]
for a,b in [('08','04'),('14B','04'),('15','04'),('15','08'),('15','14B'),('15','03')]:
    diff=r.loc['Exp'+a]-r.loc['Exp'+b]
    pairs.append(dict(model=a,reference=b,**diff.mean().to_dict(),accuracy_wins=(diff.accuracy>0).sum(),loss_wins=(diff.log_loss<0).sum()))
p=pd.DataFrame(pairs)
p.to_csv(root/'paired.csv',index=False)
print(p.round(5).to_string(index=False))
print('interaction', (r.loc['Exp15']-r.loc['Exp08']-r.loc['Exp14B']+r.loc['Exp04']).mean())
