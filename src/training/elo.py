"""Exp1: deterministic rolling Elo, validation only."""
import csv, hashlib, json, platform
from pathlib import Path
from datetime import datetime, timezone
from itertools import islice
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, log_loss, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
OUT = ROOT / "results/exp01_elo"
CONFIG = ROOT / "configs/features.json"


def read_prefix(path, count):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(islice(csv.DictReader(f), count))


def main():
    cfg = json.loads(CONFIG.read_text())["elo"]
    base = cfg["initial"]
    # The input builder writes chronological pairs of pregame and label rows.
    count = 15428 + 1230
    games = read_prefix(DATA/"pregame.csv", count)
    labels = read_prefix(DATA/"labels.csv", count)
    assert len(games) == len(labels) == count
    assert len({g["game_id"] for g in games}) == count
    assert [g["split"] for g in games] == ["train"]*15428 + ["validation"]*1230
    ratings, predictions, seasons = {}, [], []
    last_date = ""
    used = hashlib.sha256()
    for game, label in zip(games, labels):
        year = int(game["season"])
        date = game["game_date"]
        assert last_date <= date and game["game_id"] == label["game_id"]
        assert year <= 2024 and (year == 2024) == (game["split"] == "validation")
        assert game["is_home"] == "1"
        last_date = date
        if not seasons or year != seasons[-1]:
            assert year == 2011 + len(seasons)
            if seasons:
                ratings = {k:base+cfg["carry"]*(v-base) for k,v in ratings.items()}
            seasons.append(year)
        home, away = game["team_id"], game["opponent_id"]
        a, b = ratings.get(home,base), ratings.get(away,base)
        assert abs(a-float(game["elo_pre"])) < 1e-7
        assert abs(b-float(game["opp_elo_pre"])) < 1e-7
        prob = 1/(1+10**((b-a-cfg["home_bonus"])/400))
        pred = int(prob >= 0.5)
        actual = int(label["win"])
        assert actual in (0,1)
        if year == 2024:
            predictions.append(dict(game_id=game["game_id"], date=date, home_id=home,
                away_id=away, home_elo=a, away_elo=b, p_home=prob,
                prediction=pred, actual=actual, correct=int(pred==actual)))
        change = cfg["k"]*(actual-prob)
        ratings[home], ratings[away] = a+change,b-change
        used.update(json.dumps([game,label],sort_keys=True).encode())
    df = pd.DataFrame(predictions)
    y, p, pred = df.actual, df.p_home, df.prediction
    metrics = dict(model="Elo",split="validation",n=len(y),correct=int(df.correct.sum()),
        accuracy=accuracy_score(y,pred),f1=f1_score(y,pred),auc=roc_auc_score(y,p),
        log_loss=log_loss(y,p),always_home_accuracy=y.mean())
    record = dict(utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),
        pandas=pd.__version__,sklearn=sklearn.__version__,elo=cfg,seed=None,threshold=0.5,
        warmup_games=15428,validation_dates=[df.date.min(),df.date.max()],
        positive="home win",confusion_rows_actual_cols_predicted_01=confusion_matrix(y,pred,labels=[0,1]).tolist(),
        input_prefix_sha256=used.hexdigest(),test_rows_used=0,metrics=metrics,
        hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
                for f in (Path(__file__).resolve(),CONFIG,ROOT/"src/preprocessing/features.py")})
    OUT.mkdir(exist_ok=True,parents=True)
    df.to_csv(OUT/"predictions.csv",index=False)
    pd.DataFrame([metrics]).to_csv(OUT/"metrics.csv",index=False)
    with (OUT/"runs.jsonl").open("a",encoding="utf8") as f:
        f.write(json.dumps(record)+"\n")
    print(json.dumps(record,indent=2))


if __name__ == "__main__":
    main()
