"""Audit the original team logs. Run from the repository root."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/metrics/quality'
DATA = ROOT / 'data/processed'


def load():
    files = sorted((ROOT / 'data/raw/Team_Game_Logs').glob('team_game_logs_*.csv'))
    frames = []
    for file in files:
        frame = pd.read_csv(file, dtype={'game_id': str, 'team_id': str}, parse_dates=['game_date'])
        assert frame.season.eq(int(file.stem[-4:])).all()
        assert not frames or frame.columns.equals(frames[0].columns)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def audit(d):
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    fields = pd.DataFrame({'dtype': d.dtypes.astype(str), 'missing': d.isna().sum()})
    fields.to_csv(OUT / 'fields.csv', index_label='field')
    print('Shape', d.shape, 'Missing cells', fields.missing.sum())
    print(fields[fields.missing.gt(0)])
    assert not d.duplicated().any()
    assert not d.duplicated(['team_id', 'game_id']).any()
    assert not d.duplicated(['team_id', 'game_date']).any()
    g = d.groupby('game_id')
    assert g.size().eq(2).all() and g.team_id.nunique().eq(2).all()
    assert g[['season','season_type','game_date','min']].nunique().eq(1).all().all()
    assert d.season_type.isin(['regular-season','playoffs']).all()
    assert d.drop(columns=['wl','fg_pct','fg3_pct','ft_pct']).notna().all().all()
    assert d.loc[:,['min','pts','oreb','dreb','reb','ast','stl','blk','tov','pf']].ge(0).all().all()
    for key in ('fg','fg3','ft'):
        m, a, pct = (d[key + suffix] for suffix in ('m','a','_pct'))
        assert (m.ge(0) & a.ge(m)).all()
        assert pct.isna().equals(a.eq(0))
        assert (m / a - pct).abs().dropna().le(0.000501).all()
    assert (d.fg3m.le(d.fgm) & d.fg3a.le(d.fga)).all()
    assert d.pts.eq(2*d.fgm + d.fg3m + d.ftm).all()
    assert d.reb.eq(d.oreb + d.dreb).all()
    assert d.plus_minus.eq(2*d.pts - g.pts.transform('sum')).all()
    played = d['min'].gt(0)
    assert d.wl.isna().equals(~played)
    assert (d.loc[~played,'pts']==0).all()
    assert (d.loc[played,'wl'].eq('W') & d.loc[played,'plus_minus'].gt(0) |
            d.loc[played,'wl'].eq('L') & d.loc[played,'plus_minus'].lt(0)).all()
    side = d.matchup.str.split().str[1]
    assert side.isin(['vs.','@']).all()
    home = side.eq('vs.')
    ambiguous = home.groupby(d.game_id).transform('sum').ne(1)
    alerts = d.loc[ambiguous | ~played | d.isna().any(axis=1),
                   ['season','game_date','game_id','matchup']].copy()
    alerts['issue'] = 'undefined_percentage_zero_attempts'
    alerts.loc[ambiguous,'issue'] = 'no_unique_home'
    alerts.loc[~played,'issue'] = 'not_played'
    alerts.to_csv(OUT / 'exceptions.csv',index=False)
    print(alerts.groupby('issue').game_id.nunique())
    reg = d.season_type.eq('regular-season')
    eligible = reg & played & ~ambiguous
    # One row per game. Keep ambiguous games in the history, never assign an arbitrary home team.
    split = pd.cut(d.season,[0,2010,2023,2024,2026,9999],
                   labels=['archive','train','validation','test','future'])
    index = d[['game_id','game_date','season','season_type']].assign(
        split=split, history_ok=reg & played, home_known=~ambiguous,
        target_ok=eligible & split.isin(['train','validation','test']))
    index = index.drop_duplicates('game_id').sort_values(['game_date','game_id'])
    index.to_csv(DATA/'game_index.csv',index=False)
    stats = pd.crosstab(d.season,d.season_type)//2
    stats['played_regular'] = d[reg & played].groupby('season').game_id.nunique()
    stats['home_known_regular_played'] = d[eligible].groupby('season').game_id.nunique()
    teams = d[reg & played].groupby(['season','team_id']).size().groupby(level=0)
    stats['teams'], stats['min_games'], stats['max_games'] = teams.size(),teams.min(),teams.max()
    stats['split'] = split.groupby(d.season).first()
    stats.to_csv(OUT/'seasons.csv')
    summary = stats.groupby('split',observed=True).sum(numeric_only=True).iloc[:,:4]
    summary.to_csv(OUT/'splits.csv')
    print(summary.to_string())
    print('All regular / playoffs', reg.sum()//2, (~reg).sum()//2)
    train = d[eligible & home & split.eq('train')]
    balance = train.groupby('season').wl.value_counts().unstack(fill_value=0)
    balance['home_rate'] = balance.W / (balance.W + balance.L)
    balance.to_csv(OUT/'train_home.csv')
    print('Train home W/L',len(train[train.wl=='W']),len(train[train.wl=='L']),train.wl.eq('W').mean())
    print('Targets',index.target_ok.sum())
    return stats


if __name__ == '__main__':
    audit(load())

