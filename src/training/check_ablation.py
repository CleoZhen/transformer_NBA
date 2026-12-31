"""Replay validation predictions from the four best checkpoints."""
import json
import numpy as np
import pandas as pd
import torch
from sequence import ROOT, N, samples
from exp06_07 import BaseTransformer, TimeTransformer, MultiScale, Combined

if __name__ == '__main__':
    games, _, tensors = samples()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    args = [t[N:].to(device) for t in tensors[:-1]]
    rows = []
    hashes = set()
    for i, cls in enumerate([BaseTransformer, TimeTransformer, MultiScale, Combined], 4):
        folder, = (ROOT/'results').glob(f'exp0{i}_*')
        run = json.loads((folder/'runs.jsonl').read_text().splitlines()[-1])
        hashes.add(run['tensor_sha256'])
        assert run['test'] == 0
        model = cls(16,5).to(device).eval()
        model.load_state_dict(torch.load(folder/'best.pt',map_location=device,weights_only=True)['state'])
        pred = pd.read_csv(folder/'predictions.csv',dtype={'game_id':str})
        assert pred.game_id.tolist() == games.game_id.iloc[N:].tolist()
        np.testing.assert_array_equal(pred.actual, games.win.iloc[N:])
        with torch.no_grad():
            np.testing.assert_allclose(model(*args).sigmoid().cpu().numpy(),pred.p_home,atol=1e-6)
        rows.append(dict(**run['metrics'],best_epoch=run['best_epoch'],epochs=run['epochs'],
                         parameters=sum(p.numel() for p in model.parameters())))
    assert len(hashes)==1
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(ROOT/'results/exp07_combined/ablation.csv',index=False)
