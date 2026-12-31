from final_eval import *
out=OUT/'analysis'
out.mkdir(exist_ok=True)
d=pd.read_csv(OUT/'test_predictions.csv',dtype={'game_id':str})
at=s.N+s.V
base,_=all_data(s.samples())
g,_,ts=season_data(base)
assert g.game_id.iloc[at:].tolist()==d.game_id.tolist()
device='cuda' if torch.cuda.is_available() else 'cpu'
x,m,a,c,y=[v[at:].to(device) for v in ts]
bins=[-1,0,4,19,39,82]
rows=[]
with torch.no_grad():
 for k,cls in [('14B',Season),('15',Full),('08',Recency)]:
  for seed in SEEDS:
   net=cls(16,5 if k=='08' else 15).eval().to(device)
   net.load_state_dict(torch.load(RESULTS/folder(k,seed)/'best.pt',map_location=device,weights_only=True)['state'])
   def pred():
    return net(x,m,a,c[:,:5] if k=='08' else c).sigmoid().cpu().numpy()
   p=pred()
   np.testing.assert_allclose(p,d[f'{k}_{seed}'],atol=1e-6)
   for mode in (['time'] if k=='08' else ['gate','time'] if k=='15' else ['gate']):
    if mode=='gate':
     w=(net.gate(c[:,5:].reshape(-1,5)).sigmoid().reshape(-1,2)*m.any(-1)).cpu().numpy()
     hook=net.gate.register_forward_hook(lambda mod,i,o:torch.full_like(o,-100))
     q=pred()
     hook.remove()
    else:
     net.raw_rate.fill_(-100)
     q=pred()
    def loss(t):return -np.log(np.where(d.win,t,1-t))
    for lo,hi in zip([-1,4,19,39],[4,19,39,82]):
     ix=(d.prior>lo)&(d.prior<=hi)
     rows.append(dict(model=k,seed=seed,mode=mode,prior=lo+1,weight=w[ix].mean() if mode=='gate' else None,
      pp=100*np.abs(q-p)[ix].mean(),loss=(loss(q)-loss(p))[ix].mean(),net_correct=int(((p[ix]>=.5)==d.win[ix]).sum()-((q[ix]>=.5)==d.win[ix]).sum())))
t=pd.DataFrame(rows)
t.to_csv(out/'interventions.csv',index=False)
print(t.groupby(['model','mode','prior']).mean().round(5).to_string())
