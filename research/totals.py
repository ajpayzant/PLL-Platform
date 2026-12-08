"""Game-total predictors, walk-forward 2022-26. Target = home+away scores."""
import sys; sys.path.insert(0,'research')
import numpy as np, pandas as pd, data as D, game_v2 as V
from sklearn.linear_model import Ridge
G=D.games()
P=D.player_rows().sort_values(['player_id','date']).copy()
P['sp']=P.one_point_goals+2*P.two_point_goals
P['n']=P.groupby('player_id').cumcount()
for c in ['sp','shots']:
    e=P.groupby('player_id')[c].transform(lambda s: s.shift(1).ewm(halflife=10,min_periods=1).mean())
    pr=P.groupby('pos')[c].transform('mean'); k=3
    P['s_'+c]=(np.minimum(P.n,30)*e.fillna(pr)+k*pr)/(np.minimum(P.n,30)+k)
R=P.groupby(['game_id','team_id'])[['s_sp','s_shots']].sum().reset_index()
F=V.game_frame(8,1.0)
T=D.team_rows()[['game_id','team_id','is_home']].merge(R,on=['game_id','team_id'])
h=T[T.is_home==1].set_index('game_id'); a=T[T.is_home==0].set_index('game_id')
F=F.set_index('game_id'); F['pl_sp']=h.s_sp+a.s_sp; F['pl_sh']=h.s_shots+a.s_shots; F=F.reset_index()
# league level: rolling mean of last N games
F=F.sort_values('date')
for N in (30,60,120):
    F[f'lvl{N}']=F.total.shift(1).rolling(N,min_periods=10).mean()
F['ssn_lvl']=F.groupby('season').total.transform(lambda s: s.shift(1).expanding().mean())
specs={'lvl60':[], 'pl_sp':['pl_sp'],'dfn+off':['dfn','off'],'pace':['pace'],'pl_sp+dfn':['pl_sp','dfn'],
       'pl_sp+dfn+pace':['pl_sp','dfn','pace'],'all':['pl_sp','pl_sh','dfn','off','pace','r_tot']}
rows=[]
for lv in ('lvl30','lvl60','lvl120'):
  for name,f in specs.items():
    for al in (5,50,500):
      out=[]
      for w in sorted(F[F.season>=2022].weekend.unique()):
        tr=F[(F.weekend<w)].dropna(subset=f+['total',lv]); te=F[F.weekend==w].copy()
        base_tr=tr[lv]; base_te=te[lv]
        if f:
          mu,sd=tr[f].mean(),tr[f].std(); m=Ridge(alpha=al).fit((tr[f]-mu)/sd,tr.total-base_tr)
          te['pt']=base_te+m.predict((te[f].fillna(mu)-mu)/sd)
        else: te['pt']=base_te
        out.append(te)
      p=pd.concat(out)
      by=p.groupby('season').apply(lambda g: np.mean(np.abs(g.pt-g.total)))
      rows.append(dict(level=lv,spec=name,alpha=al,mae=np.mean(np.abs(p.pt-p.total)),corr=np.corrcoef(p.pt,p.total)[0,1],
                       bias=np.mean(p.pt-p.total),**{f'm{k}':v for k,v in by.items()}))
      if not f: break
X=pd.DataFrame(rows).sort_values('mae'); pd.set_option('display.width',250); print(X.round(3).head(20).to_string(index=False))
c=F[F.season>=2022]; print('const all-time mean MAE', np.mean(np.abs(c.total-F[F.season<2022].total.mean())))
