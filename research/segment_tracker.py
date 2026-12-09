# usage: python research/segment_tracker.py base final_cal   (targeted calibration segments across backtest runs)
"""Targeted segment check across runs: the groups each fix aims at, bias% and MAE."""
import sys, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); from pll import model as M
g, T, P = M.load_data()
bio = pd.read_parquet('data/curated_data/all_requested_seasons/player_bios.parquet')[['player_id', 'dob']]
bio['player_id'] = bio.player_id.astype(str)
P = P.sort_values(['player_id', 'date']); P['cg'] = P.groupby('player_id').cumcount()
P['cpg'] = P.groupby('player_id').points.transform(lambda s: s.shift(1).expanding().mean())
P = P.merge(bio, on='player_id', how='left').merge(g[['game_id', 'competition_type']].rename(columns={'competition_type': 'ct'}), on='game_id')
P['age'] = (P.date - pd.to_datetime(P.dob)).dt.days / 365.25
K = P[['game_id', 'player_id', 'cg', 'cpg', 'age', 'ct']]
rows = []
for tag in sys.argv[1:]:
    B = pd.read_parquet(str(Path(__file__).resolve().parent / 'backtests' / f'v2_{tag}_players.parquet')).merge(K, on=['game_id', 'player_id'])
    am = B.pos.isin(['A', 'M'])
    segs = {
        'debut A/M points': (B.stat == 'points') & am & (B.cg == 0),
        'debut D/LSM/SSDM points': (B.stat == 'points') & B.pos.isin(['D', 'LSM', 'SSDM']) & (B.cg == 0),
        'A/M points 3+ ppg pre-game': (B.stat == 'points') & am & (B.cpg >= 3) & (B.cg >= 5),
        'A/M points age 33+': (B.stat == 'points') & am & (B.age >= 33),
        'A/M goals age 33+': (B.stat == 'goals') & am & (B.age >= 33),
        'A/M points age 30-33': (B.stat == 'points') & am & (B.age >= 30) & (B.age < 33),
        'A/M points under 25': (B.stat == 'points') & am & (B.age < 25),
        'A/M points playoffs': (B.stat == 'points') & am & (B.ct == 'post'),
        'A/M points regular': (B.stat == 'points') & am & (B.ct == 'regular'),
        'FO wins (FO)': (B.stat == 'faceoffs_won') & (B.pos == 'FO'),
        'saves': (B.stat == 'saves'),
        'D/LSM/SSDM GB': (B.stat == 'ground_balls') & B.pos.isin(['D', 'LSM', 'SSDM']),
    }
    for nm, m in segs.items():
        d = B[m]
        rows.append(dict(run=tag, seg=nm, n=len(d), actual=d.actual.mean(), proj=d['mean'].mean(),
                         bias_pct=(d['mean'].sum() / d.actual.sum() - 1) * 100, mae=(d['mean'] - d.actual).abs().mean()))
    fo = B[(B.stat == 'faceoffs_won') & (B.pos == 'FO') & (B['mean'] >= 6)]
    for k in (8, 10, 12, 14, 16):
        rows.append(dict(run=tag, seg=f'FO P(>={k}) pred-act pts', n=len(fo), bias_pct=(fo[f'ge{k}'].mean() - (fo.actual >= k).mean()) * 100))
R = pd.DataFrame(rows)
pd.set_option('display.width', 200)
print(R.pivot_table(index='seg', columns='run', values='bias_pct', sort=False).round(1).to_string())
print(R.pivot_table(index='seg', columns='run', values='mae', sort=False).round(3).dropna().to_string())
