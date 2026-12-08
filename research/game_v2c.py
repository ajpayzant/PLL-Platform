"""Non-hindsight home edge: estimated from training games since 2022 (with shrink to 0), vs fixed values."""
import sys; sys.path.insert(0,'research')
import numpy as np, pandas as pd, data as D, game_models as M, game_v2 as V
from scipy.stats import norm
from sklearn.linear_model import Ridge
F = V.game_frame(4, 0.5)
test=[2022,2023,2024,2025,2026]
def run(hmode, mf=['ss'], alpha=5.0, shrink=1.0, F=F):
    out=[]
    for w in sorted(F[F.season.isin(test)].weekend.unique()):
        tr=F[(F.weekend<w)].dropna(subset=mf+['margin']); te=F[F.weekend==w].copy()
        mu,sd=tr[mf].mean(),tr[mf].std(); X=(tr[mf]-mu)/sd
        rm=Ridge(alpha=alpha,fit_intercept=False).fit(X,tr.margin-tr.margin.mean())
        if isinstance(hmode,float): b=hmode
        else:
            r=tr[tr.season>=2022].margin; n=len(r); b=r.mean()*n/(n+hmode) if n else 0.0  # shrink, hmode=prior games
        pm=b+rm.predict((te[mf].fillna(mu)-mu)/sd)
        sig=(tr.margin-tr.margin.mean()-rm.predict(X)).tail(250).std()
        te['p_home']=0.5+(norm.cdf(pm/sig)-0.5)*shrink; te['pred_h']=12+pm/2; te['pred_a']=12-pm/2; te['b']=b; te['coef']=rm.coef_[0]
        out.append(te)
    return pd.concat(out)
rows=[]
for h in [0.0,0.2,0.4,0.6,0.8,50,100,200]:
    p=run(h); s=M.score(p,'')
    by=p.groupby('season').apply(lambda g: np.mean((g.p_home-g.home_win)**2))
    rows.append(dict(home=h,brier=s['brier'],acc=s['acc'],ll=s['logloss'],b_used=p.b.mean(),**{f'b{k}':v for k,v in by.items()}))
print(pd.DataFrame(rows).round(4).to_string(index=False))
p=run(100); print(p.groupby('season')[['b','coef']].mean().round(3))
