"""Which pre-game team signals predict game margin and total, and are they stable across seasons?
For each signal: home-minus-away difference vs actual margin (corr per season), and home+away vs total."""
import sys; sys.path.insert(0, 'research')
import numpy as np, pandas as pd, data as D, game_models as M
G = D.games()
rows = []
for hl, cw in [(4, .5), (8, .5), (16, .5), (8, 0.0), (8, 1.0)]:
    T = M.team_features(hl, cw)
    T['f_net'] = T.f_scores - T.f_opp_scores
    T['f_shot_share'] = T.f_shots / (T.f_shots + T.f_opp_shots)
    T['f_sog_share'] = T.f_shots_on_goal / (T.f_shots_on_goal + T.f_opp_shots_on_goal)
    T['f_to_net'] = T.f_opp_turnovers - T.f_turnovers
    T['f_gb_share'] = T.f_ground_balls / (T.f_ground_balls + T.f_opp_ground_balls)
    T['f_pdo'] = T.f_shot_pct + T.f_save_pct
    feats = ['f_net', 'f_scores', 'f_opp_scores', 'f_shot_share', 'f_sog_share', 'f_fo_pct', 'f_save_pct',
             'f_shot_pct', 'f_to_net', 'f_gb_share', 'f_pdo', 'f_two_point_goals', 'f_times_man_up']
    h = T[T.is_home == 1].set_index('game_id'); a = T[T.is_home == 0].set_index('game_id')
    for f in feats:
        d = (h[f] - a[f]).rename('d'); s = (h[f] + a[f]).rename('s')
        x = pd.concat([d, s], axis=1).join(G.set_index('game_id')[['margin', 'total', 'season', 'is_post']]).dropna()
        x = x[x.season >= 2021]
        per = x.groupby('season').apply(lambda g: np.corrcoef(g.d, g.margin)[0, 1])
        pt = x.groupby('season').apply(lambda g: np.corrcoef(g.s, g.total)[0, 1])
        rows.append(dict(hl=hl, carry=cw, feat=f, r_margin=np.corrcoef(x.d, x.margin)[0, 1],
                         r_margin_min=per.min(), r_margin_by=per.round(2).tolist(),
                         r_total=np.corrcoef(x.s, x.total)[0, 1], r_total_by=pt.round(2).tolist()))
R = pd.DataFrame(rows)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
print(R.sort_values('r_margin', ascending=False).head(25).round(3).to_string(index=False))
print(R.sort_values('r_total', ascending=False).head(12)[['hl','carry','feat','r_total','r_total_by']].round(3).to_string(index=False))
