"""Frozen checkpoint diagnostics. Only training and validation data are read."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score
from repeat import MODELS, SEEDS, RESULTS, location
from sequence import samples, N

@torch.no_grad()
def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    games, _, data = samples()
    x, mask, age, c, y = [v[N:].to(device) for v in data]
    y = y.cpu().numpy()
    length = mask.sum(-1).flatten()
    full = length == 20
    print('Team counts', [(length <= k).sum().item() for k in (5,10,19,20)])
    out = RESULTS/'diagnostics'
    out.mkdir(exist_ok=True)
    rows, gates, biases = [], [], []
    for name, cls in list(MODELS.items())[1:]:
        for seed in SEEDS:
            folder = RESULTS/location(name,seed)
            model = cls(16,5).to(device).eval()
            model.load_state_dict(torch.load(folder/'best.pt',map_location=device,weights_only=True)['state'])
            def predict(days=age):
                return model(x,mask,days,c).sigmoid().cpu().numpy().astype(float)
            captured = []
            if hasattr(model,'gate'):
                h = model.gate.register_forward_hook(lambda m,i,o: captured.append(o.softmax(-1)))
            ref = predict()
            if captured:
                h.remove()
            saved = pd.read_csv(folder/'predictions.csv',dtype={'game_id':str})
            assert saved.game_id.tolist() == games.game_id.iloc[N:].tolist()
            np.testing.assert_allclose(ref,saved.p_home,atol=1e-6)
            key = dict(model=name,seed=seed)
            def report(mode,p):
                rows.append(dict(**key,mode=mode,mean_abs_pp=100*np.abs(p-ref).mean(),
                    flips=int(((p>=.5)!=(ref>=.5)).sum()),loss_delta=log_loss(y,p)-log_loss(y,ref),
                    auc_delta=roc_auc_score(y,p)-roc_auc_score(y,ref)))
            if hasattr(model,'day_bias'):
                np.testing.assert_array_equal(predict(age+7*mask.long()),ref)
                b = model.day_bias.clone()
                biases.append(dict(**key,mean_head_range=(b.amax(1)-b.amin(1)).mean().item()))
                model.day_bias.zero_()
                report('zero_bias',predict())
                model.day_bias.copy_(b)
            if captured:
                w = captured[0][full]
                for j,size in enumerate([5,10,20]):
                    gates.append(dict(**key,window=size,n=len(w),weight=w[:,j].mean().item(),
                                      sd=w[:,j].std().item(),top=(w.argmax(1)==j).float().mean().item()))
                for mode,logits in [('uniform',w.new_zeros(3)),('fixed_mean',w.mean(0).log()),
                                    ('only20',w.new_tensor([-100.,-100.,0.]))]:
                    hook = model.gate.register_forward_hook(lambda m,i,o: logits.expand_as(o))
                    report(mode,predict())
                    hook.remove()
            print(name,seed,flush=True)
    for stem,records,group in [('effects',rows,['model','mode']),('gates',gates,['model','window']),
                               ('bias',biases,['model'])]:
        frame = pd.DataFrame(records)
        frame.to_csv(out/(stem+'.csv'),index=False)
        print(frame.drop(columns='seed').groupby(group).mean().to_string())

if __name__ == '__main__':
    main()
