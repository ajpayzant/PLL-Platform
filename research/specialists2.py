"""Fixes on the specialist models: walk-forward linear calibration of the saves mean, and a beta-binomial
(game-to-game varying win rate) for FO wins, concentration fit by MLE on prior weekends."""
import sys; sys.path.insert(0,'research')
import numpy as np, pandas as pd, data as D, specialists as S
from scipy.special import betaln, gammaln
from scipy.optimize import minimize_scalar
RNG=np.random.default_rng(11); NS=4000
TEST=S.TEST
def walk_cal(R, xcol, ycol, lo=0.3, hi=1.2, back=50):
    out=np.full(len(R),np.nan); R=R.reset_index(drop=True)
    for w in R.weekend.unique():
        past=R[(R.weekend<w)&(R.weekend>=w-back)]; cur=(R.weekend==w).to_numpy()
        if len(past)<60: out[cur]=R.loc[cur,xcol]; continue
        x,y=past[xcol].to_numpy(),past[ycol].to_numpy(); b=np.clip(np.cov(x,y)[0,1]/np.var(x),lo,hi); a=y.mean()-b*x.mean()
        out[cur]=a+b*R.loc[cur,xcol]
    return out
# ---- saves: need out-of-sample preds for earlier weekends too, so rerun saves() on 2021+ test window
S.TEST=[2021,2022,2023,2024,2025,2026]
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): R=S.saves()
R=R.sort_values('weekend').reset_index(drop=True)
R['struct']=R.e_sog*R.svp_400
R['blend']=0.5*R.struct+0.5*R.eb
for c in ('struct','blend','eb'):
    R[c+'_cal']=walk_cal(R,c,'saves')
T=R[R.season.isin(TEST)]; y=T.saves.to_numpy()
print('SAVES n',len(T))
for c in ('eb','struct','blend','eb_cal','struct_cal','blend_cal'):
    m=T[c].to_numpy(); print(f'  {c:11s} MAE {np.mean(np.abs(m-y)):.3f} bias {np.mean(m-y):+.3f} corr {np.corrcoef(m,y)[0,1]:.3f}')
# distribution on best mean: NB fit by MLE on residuals of prior weekends
from player_v2 import fit_r_mle
best='blend_cal'
r=fit_r_mle(R[R.season<2023].saves.to_numpy(), R[R.season<2023][best].to_numpy())
mu=T[best].to_numpy()
for name,dr in (('nb',RNG.negative_binomial(r, r/(r+mu[:,None]), size=(len(T),NS))),('pois',RNG.poisson(mu[:,None],size=(len(T),NS)))):
    L=S.line_table(y,dr,22); print(f'  {name} (r={r:.1f}) mean Brier {L.brier.mean():.4f} base {L.base.mean():.4f} mean|cal| {np.mean(np.abs(L.pred-L.hit)):.3f}')
    if name=='nb': print(L.round(3).to_string(index=False))
T.to_parquet(D.OUT/'saves_preds2.parquet',index=False)

# ---- faceoffs: beta-binomial
S.TEST=[2021,2022,2023,2024,2025,2026]
with contextlib.redirect_stdout(io.StringIO()): S.faceoffs()
F=pd.read_parquet(D.OUT/'fo_preds.parquet').sort_values('weekend').reset_index(drop=True)
F['mean']=F.e_draws*F.p_40
F['mean_cal']=walk_cal(F,'mean','faceoffs_won',0.6,1.3)
def bb_nll(logc, w, n, p):
    c=np.exp(logc); a=p*c; b=(1-p)*c
    return -np.sum(gammaln(n+1)-gammaln(w+1)-gammaln(n-w+1)+betaln(w+a,n-w+b)-betaln(a,b))
tr=F[F.season<2023]
pc=np.clip(tr.mean_cal/tr.e_draws,0.05,0.95)
res=minimize_scalar(lambda lc: bb_nll(lc,tr.faceoffs_won.to_numpy(),tr.faceoffs.to_numpy(),pc.to_numpy()),bounds=(0,8),method='bounded')
conc=float(np.exp(res.x)); print(f'\nFO beta-binomial concentration {conc:.1f} (implied game-to-game sd of win% {np.sqrt(0.25/(conc+1)):.3f})')
T=F[F.season.isin(TEST)]; y=T.faceoffs_won.to_numpy()
for c in ('eb','mean','mean_cal'):
    m=T[c].to_numpy(); print(f'  {c:9s} MAE {np.mean(np.abs(m-y)):.3f} bias {np.mean(m-y):+.3f} corr {np.corrcoef(m,y)[0,1]:.3f}')
ed=T.e_draws.to_numpy(); p=np.clip(T.mean_cal.to_numpy()/ed,0.05,0.95)
d=tr.faceoffs.to_numpy(); e=tr.e_draws.to_numpy(); ex=((d-e)**2-e).sum()/(e**2).sum(); rd=1e3 if ex<=1e-3 else 1/ex
draws=RNG.negative_binomial(rd, rd/(rd+ed[:,None]), size=(len(T),NS))
pp=RNG.beta(p[:,None]*conc,(1-p[:,None])*conc,size=(len(T),NS))
wins=RNG.binomial(draws,pp); L1=S.line_table(y,wins,26)
wins0=RNG.binomial(draws,p[:,None]); L0=S.line_table(y,wins0,26)
print(f'  binomial mean Brier {L0.brier.mean():.4f} |cal| {np.mean(np.abs(L0.pred-L0.hit)):.3f}')
print(f'  beta-bin mean Brier {L1.brier.mean():.4f} |cal| {np.mean(np.abs(L1.pred-L1.hit)):.3f}  base {L1.base.mean():.4f}')
print(L1.round(3).to_string(index=False))
