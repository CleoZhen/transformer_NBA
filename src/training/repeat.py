"""Repeat Exp4-7 with shared seeds, retaining the original seed-42 runs."""
import json
from sequence import ROOT, train
from exp06_07 import BaseTransformer, TimeTransformer, MultiScale, Combined

MODELS = dict(exp04_transformer=BaseTransformer, exp05_time=TimeTransformer,
              exp06_multiscale=MultiScale, exp07_combined=Combined)
SEEDS = (42, 43, 44, 45, 46)
RESULTS = ROOT / 'results'


def load_run(folder):
    return json.loads((RESULTS/folder/'runs.jsonl').read_text().splitlines()[-1])


def location(name, seed):
    return name if seed == 42 else f'multiseed/{seed}/{name}'


def repeat():
    digest = load_run('exp04_transformer')['tensor_sha256']
    for seed in SEEDS:
        for name, cls in MODELS.items():
            folder = location(name, seed)
            settings = dict(load_run(name)['settings'], seed=seed)
            if not (RESULTS/folder/'runs.jsonl').exists():
                print('Training', folder, flush=True)
                train(cls, folder, settings)
            rec = load_run(folder)
            assert rec['settings'] == settings and rec['test'] == 0
            assert rec['tensor_sha256'] == digest and rec['metrics']['n'] == 1230
            print('Verified',folder,flush=True)


if __name__ == '__main__':
    repeat()
