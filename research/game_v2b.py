"""Robustness on the shot-share game model: home-edge handling and probability shrink."""
import sys; sys.path.insert(0,'research')
import numpy as np, pandas as pd, data as D, game_models as M, game_v2 as V
from scipy.stats import norm
from sklearn.linear_model import Ridge
F = V.game_frame(4, 0.5)
F['rest_d'] = 0.0
test=[2022,2023,2024,2025,2026]
rows=[]
for mf in (['ss'], ['ss','ss_pl'], ['ss','net'], ['ss','ss_pl','fo','gk']):
  for hmode in ('all','recent2','zero','fixed0.4'):
    for shrink in (1.0, 0.8, 0.6):
      out=[]
      for w in sorted(F[F.season.isin(test)].weekend.unique()):
        tr=F[(F.weekend<w)].dropna(subset=mf+['margin']); te=F[F.weekend==w].copy()
        mu,sd=tr[mf].mean(),tr[mf].std()
        X=(tr[mf]-mu)/sd
        rm=Ridge(alpha=5.0,fit_intercept=False).fit(X,tr.margin-tr.margin.mean())
        if hmode=='all': b=tr.margin.mean()
        elif hmode=='recent2': b=tr[tr.season>=tr.season.max()-1].margin.mean()
        elif hmode=='zero': b=0.0
        else: b=0.4
        pm=b+rm.predict((te[mf].fillna(mu)-mu)/sd)
        sig=(tr.margin-tr.margin.mean()-rm.predict(X)).tail(250).std()
        p=norm.cdf(pm/sig); te['p_home']=0.5+(p-0.5)*shrink
        te['pred_h']=te.h_scores*0+12+pm/2; te['pred_a']=12-pm/2
        out.append(te)
      p=pd.concat(out); s=M.score(p,'')
      by=p.groupby('season').apply(lambda g: np.mean((g.p_home-g.home_win)**2))
      acc=p.groupby('season').apply(lambda g: np.mean((g.p_home>.5)==g.home_win))
      rows.append(dict(feats='+'.join(mf),home=hmode,shrink=shrink,brier=s['brier'],acc=s['acc'],worst=by.max(),
                       **{f'b{k}':v for k,v in by.items()},**{f'a{k}':v for k,v in acc.items()}))
R=pd.DataFrame(rows).sort_values('brier'); pd.set_option('display.width',300)
print(R.round(4).head(20).to_string(index=False))
print('\nsorted by worst season:'); print(R.sort_values('worst').round(4).head(8).to_string(index=False))
