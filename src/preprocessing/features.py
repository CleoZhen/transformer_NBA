"""Build team-game candidates and a separate pregame-only target table."""
from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
CFG = json.loads((ROOT/"configs/features.json").read_text())
PRE = sum(CFG["pregame"].values(), [])
POST = sum(CFG["history_only"].values(), [])
KEY = ["game_id","game_date","season","split","team_id","opponent_id","target_ok"]
assert set(PRE).isdisjoint(POST)
assert set(CFG["selected_current"]) <= set(PRE)
assert set(CFG["selected_history"]) <= set(PRE+POST)


def load():
    idx = pd.read_csv(DATA/"game_index.csv", dtype={"game_id":str}, parse_dates=["game_date"])
    idx = idx[idx.history_ok & idx.split.isin(["train","validation","test"])]
    raw = pd.concat(pd.read_csv(ROOT/f"data/raw/Team_Game_Logs/team_game_logs_{s}.csv",
                    dtype={"game_id":str}, parse_dates=["game_date"]) for s in sorted(idx.season.unique()))
    d = raw.merge(idx,on=["season","game_id","game_date","season_type"],validate="many_to_one")
    assert len(d)==2*len(idx) and d.groupby("game_id").size().eq(2).all()
    assert not d.duplicated(["team_id","game_date"]).any()
    return d.sort_values(["game_date","game_id","team_id"]).reset_index(drop=True)


def ratings(d):
    # Record both pregame values before applying the match result.
    cfg = CFG["elo"]
    base, scores, last = cfg["initial"], {}, None
    result = np.empty(len(d))
    for i in range(0,len(d),2):
        season = d.season.iat[i]
        if last is not None and season != last:
            scores = {t:base+cfg["carry"]*(s-base) for t,s in scores.items()}
        last = season
        a,b = d.team_id.iat[i],d.team_id.iat[i+1]
        ra,rb = scores.get(a,base),scores.get(b,base)
        result[i:i+2] = ra,rb
        p = 1/(1+10**((rb-ra-cfg["home_bonus"]*d.is_home.iat[i])/400))
        change = cfg["k"]*(d.win.iat[i]-p)
        scores[a],scores[b] = ra+change,rb-change
    return result


def build(d):
    d = d.copy()
    # Adjacent rows are the two teams in one game, including games without known home.
    other = np.arange(len(d)) ^ 1
    def opp(s):
        return s.iloc[other].to_numpy()
    assert (d.game_id==opp(d.game_id)).all() and (d.team_id!=opp(d.team_id)).all()
    d["opponent_id"] = opp(d.team_id)
    d["is_home"] = np.where(d.home_known,np.where(d.matchup.str.contains(" vs. ",regex=False),1,-1),0)
    d["win"] = d.wl.eq("W").astype(int)
    assert (d.win+opp(d.win)==1).all()
    d["elo_pre"] = ratings(d)
    g = d.groupby(["team_id","season"],sort=False)
    d["rest_days"] = g.game_date.diff().dt.days-1
    d["opener"] = d.rest_days.isna().astype(int)
    d["b2b"] = d.rest_days.eq(0).astype(int)
    for days in (7,14):
        d[f"games{days}"] = g.game_date.transform(
            lambda x: np.arange(len(x))-x.searchsorted(x-pd.Timedelta(days=days)))
    for k in ["elo_pre","rest_days","b2b","games7","games14","opener"]:
        d["opp_"+k] = opp(d[k])
    d["elo_diff"] = d.elo_pre-d.opp_elo_pre
    d["rest_diff"] = d.rest_days-d.opp_rest_days

    # Box-score features are only available after this game.
    est = d.fga+0.44*d.fta-d.oreb+d.tov
    poss = (est+opp(est))/2
    assert (poss>0).all()
    d["possessions"] = poss
    d["off_rating"] = 100*d.pts/poss
    d["def_rating"] = opp(d.off_rating)
    d["margin"] = d.plus_minus
    d["efg"] = (d.fgm+0.5*d.fg3m)/d.fga
    d["tov_rate"] = d.tov/(d.fga+0.44*d.fta+d.tov)
    d["orb_rate"] = d.oreb/(d.oreb+opp(d.dreb))
    d["ft_rate"] = d.fta/d.fga
    for k in ["efg","tov_rate","orb_rate","ft_rate"]:
        d["opp_"+k] = opp(d[k])
    d["pace"] = poss*240/d["min"]
    d["three_share"] = d.fg3a/d.fga
    d["assist_ratio"] = d.ast/d.fgm
    d["stl100"] = 100*d.stl/poss
    d["blk100"] = 100*d.blk/poss
    assert np.isfinite(d[POST+["elo_pre","elo_diff"]]).all().all()
    assert np.allclose(d.off_rating-d.def_rating,100*d.margin/poss)
    assert np.allclose(d.elo_diff,-opp(d.elo_diff))
    return d[KEY+PRE+POST+["possessions"]]


if __name__=="__main__":
    raw = load()
    t = build(raw)
    home = t[t.target_ok & t.is_home.eq(1)]
    assert len(home)==raw[raw.target_ok].game_id.nunique()
    # Counterfactual check: reversing a game's result cannot alter its pregame inputs.
    sub = raw.iloc[:400].copy()
    sub.loc[398:399,"wl"] = sub.loc[398:399,"wl"].map({"W":"L","L":"W"})
    pd.testing.assert_frame_equal(t.iloc[:400][PRE],build(sub)[PRE])
    t.to_csv(DATA/"team_features.csv",index=False)
    home[KEY+PRE].to_csv(DATA/"pregame.csv",index=False)
    home[["game_id","win"]].to_csv(DATA/"labels.csv",index=False)
    print(t.shape,home.shape,home.groupby("split").size())
    print(t.isna().sum().loc[lambda x:x>0])
    print("Training home wins",home.loc[home.split.eq("train"),"win"].sum())
