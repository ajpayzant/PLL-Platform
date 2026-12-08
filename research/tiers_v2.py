"""Model v2 accuracy by player tier: named stars, high usage, mid-pack with long history, little history."""
import sys; sys.path.insert(0,'research')
import numpy as np, pandas as pd, data as D
B=pd.read_parquet('model/backtests/v2_final_players.parquet'); B['player_id']=B.player_id.astype(str)
P=D.player_rows().sort_values(['player_id','date']).copy()
P['career_gp']=P.groupby('player_id').cumcount()          # games before this one
P['pts_e']=P.groupby('player_id').points.transform(lambda s: s.shift(1).ewm(halflife=10,min_periods=3).mean())
meta=P[['game_id','player_id','full_name','career_gp','pts_e']]
B=B.merge(meta,on=['game_id','player_id'],how='left')
STARS=['Michael Sowers','CJ Kirst','Chris Kavanagh','Pat Kavanagh','Marcus Holman','Matt Campbell','Bryan Costabile']
B['star']=B.full_name.isin(STARS)
off=B.pos.isin(['A','M'])
def tier(r):
    if r.star: return '1 named stars'
    if not (r.pos in ('A','M')): return None
    if r.career_gp<5: return '4 A/M <5 career games'
    if pd.notna(r.pts_e) and r.pts_e>=2.0: return '2 other high usage (>=2 pts/g)'
    if r.career_gp>=30: return '3 mid-pack, 30+ games'
    return '3b mid-pack, 5-29 games'
B['tier']=B.apply(tier,axis=1)
KM=30
def summ(d):
    y=d.actual.to_numpy(); m=d['mean'].to_numpy(); nv=d.naive.to_numpy()
    k=np.clip(np.floor(m).astype(int)+1,1,KM); pk=d[[f'ge{x}' for x in range(1,KM+1)]].to_numpy()[np.arange(len(d)),k-1]; hit=(y>=k)
    ok=~np.isnan(nv)
    return pd.Series(dict(n=len(d),actual=y.mean(),proj=m.mean(),bias=(m-y).mean(),bias_pct=(m-y).mean()/max(y.mean(),1e-9)*100,
        mae=np.abs(m-y).mean(),mae_naive=np.abs(nv[ok]-y[ok]).mean() if ok.any() else np.nan,
        corr=np.corrcoef(m,y)[0,1] if m.std()>0 else np.nan,line_brier=np.mean((pk-hit)**2),pred_hit=pk.mean(),act_hit=hit.mean()))
pd.set_option('display.width',250)
for st in ['points','goals','assists','shots','shots_on_goal']:
    d=B[(B.stat==st)&B.tier.notna()]
    print(f'\n=== {st}'); print(d.groupby('tier').apply(summ).round(3).to_string())
print('\n=== named stars, points, per player')
d=B[(B.stat=='points')&B.star]
print(d.groupby('full_name').apply(summ)[['n','actual','proj','bias','mae','mae_naive','line_brier','pred_hit','act_hit']].round(2).to_string())
# star props at higher lines: calibration of P(points >= k) for k=2..6
print('\n=== named stars: P(points >= k) predicted vs actual')
for k in range(2,8):
    print(k, round(d[f'ge{k}'].mean(),3), round((d.actual>=k).mean(),3))
hu=B[(B.stat=='points')&B.tier.isin(['1 named stars','2 other high usage (>=2 pts/g)'])]
print('\n=== all high-usage (stars + >=2 pts/g): P(points >= k)')
for k in range(2,8): print(k, round(hu[f'ge{k}'].mean(),3), round((hu.actual>=k).mean(),3), len(hu))
# by projection bucket: is the top end compressed?
pp=B[(B.stat=='points')&off].copy(); pp['bucket']=pd.cut(pp['mean'],[0,.5,1,1.5,2,2.5,3,3.5,5])
print('\n=== points: projected bucket vs actual (all A/M)')
print(pp.groupby('bucket').agg(n=('actual','size'),proj=('mean','mean'),actual=('actual','mean')).round(3).to_string())

print('\n=== elite defined from PRIOR data only (career pts/g over prior games, min 15 games)')
P['cpg']=P.groupby('player_id').points.transform(lambda s: s.shift(1).expanding().mean())
B2=B.merge(P[['game_id','player_id','cpg']],on=['game_id','player_id'],how='left')
d=B2[(B2.stat=='points')&B2.pos.isin(['A','M'])&(B2.career_gp>=15)].copy()
d['prior_tier']=pd.cut(d.cpg,[0,1,2,2.75,3.5,9],labels=['<1','1-2','2-2.75','2.75-3.5','3.5+'])
print(d.groupby('prior_tier').apply(summ)[['n','actual','proj','bias','bias_pct','mae','mae_naive','line_brier']].round(3).to_string())
for st in ['goals','shots']:
    e=B2[(B2.stat==st)&B2.pos.isin(['A','M'])&(B2.career_gp>=15)].copy(); e['prior_tier']=pd.cut(e.cpg,[0,1,2,2.75,3.5,9])
    print(st); print(e.groupby('prior_tier').apply(summ)[['n','actual','proj','bias_pct','mae','mae_naive']].round(3).to_string())
print('\n=== stars: bias by their career stage (games before)')
s=B[(B.stat=='points')&B.star].copy(); s['stage']=pd.cut(s.career_gp,[-1,9,24,200],labels=['0-9','10-24','25+'])
print(s.groupby('stage').apply(summ)[['n','actual','proj','bias','mae','mae_naive']].round(2).to_string())
print('\n=== rookies (<5 games) by position and whether they were offered-type (top-5 projected on team)')
r=B[(B.stat=='points')&(B.career_gp<5)&B.pos.isin(['A','M'])]
print(r.groupby('pos').apply(summ)[['n','actual','proj','bias','mae','mae_naive']].round(3).to_string())
