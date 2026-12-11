# PLL Platform

One repo for Premier Lacrosse League data, the projection model and two Streamlit apps:

| App | Entry | What it is |
|---|---|---|
| **PLL Projections** | `projections_app.py` | Game and player projections for upcoming games: true-odds moneyline / spread / total, every player prop with true odds (balanced oX.5 lines), lineups with player and team ratings, BOSS Tool export, Trends (form, streaks, hit rates, matchups, milestones), Season pages (Standings, Playoffs, Player totals, Teams: rest-of-season or next-season standings, playoff and title odds, player totals and leader odds, roster / depth chart / team strength overrides), graded history. |
| **PLL Analytics** | `analytics_app.py` | Stats-only reference, no projections. League (schedule, Game centre with score flow and runs, leaderboards), Teams (profiles, styles, Possessions & shooting, matchup history), Players (PAR ratings, profiles, Assist network, goalies & faceoffs, comparisons). Use it alongside the Projections app when deciding on overrides. |

Both apps read the same data: a warehouse built by GitHub Actions and published to this repo's
release tagged `data`. Nothing under `data/` is committed.

```
pipeline/     scrape the PLL stats API + roster pages, build the warehouse, publish the release
pll/          model.py (projection engine), live.py (schedule, default lineups, overrides),
              pricing.py + boss.py (true odds, BOSS export), history.py (saved projections + grading),
              store.py (saved lineups), cloud.py + db.py (data release sync, DuckDB), ui.py (shared look)
analytics/    the Analytics app's pages and query / metric library (analytics/pbp.py: play-by-play + ratings loaders)
pll/season.py   season simulation: standings, 2025+ playoff format, player season totals
pll/trends.py   slate trends (context only, never feeds a projection)
pll/ratings.py  PAR: points added per game above replacement. Two versions: performance (Analytics: what a
                player's games were worth, accounts for game margins at corr 0.93) and predictive (Projections:
                roster-change / off-season team adjustments; research/ratings_eval.py). Review: research/par_review/
research/     walk-forward backtest, segment reviews and the write-ups behind the model
tests/        model invariants, table-scope checks, headless render of every page
```

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run projections_app.py        # or analytics_app.py
```

On first start each app downloads the latest data release (about 20 MB) into `data/`. To build the
data yourself instead, put the stats-API token in `.env` (see `.env.example`) and run:

```bash
python pipeline/run_all.py              # cached API responses make re-runs quick
PLL_DATA_SYNC=0 streamlit run projections_app.py   # keep the local build; don't sync the release
```

## How projections work

`pll/model.py`, fitted on every game before the projection date (walk-forward):

- **Game**: margin = home edge + ridge on recent shot share; total = rolling league level adjusted for
  both teams' offence and defence, blended 75/25 with the active players' projections; playoff total
  multiplier shrunk toward 1. Scores come from a correlated simulation (ties go to overtime).
- **Players**: recency-weighted rates shrunk toward position averages by games played (sample size is
  the only shrinkage), adjusted for opponent-allowed at the position and game context, plus a decline
  after age 30, recent shot volume for shots and SOG, and a fitted debut prior for new players.
  Player stats are drawn inside each game simulation, so they add up to the team's score.
- **Specialists**: saves from save rate × opponent SOG; faceoff wins from the simulated game's draw
  count × share × log5 against the opponent's active specialist.
- **Season roster changes**: a player moving teams, sitting or returning shifts team strength by his
  predictive PAR (`pll/season.player_value`; off-season moves damped by 0.6).
- No odds are used anywhere.

Accuracy on 2020–2026 games the model had not seen (`research/RESULTS.md`, `research/CALIBRATION.md`):
win Brier 0.239 (coin flip 0.250); every player stat beats each player's own recency-weighted
average on main-line Brier (the pricing metric), and on mean error for all but assists, caused
turnovers and 2-point goals, which are within 0.006 of it.

## Using the Projections app

- **Slate**: every game on a date (game cards, all players, goalies and faceoffs; a Faceoffs view
  with win %, projected FOW and balanced lines).
- **Game**: one game in depth; alternate lines; projected vs actual once final; **BOSS export**;
  an Edit lineup tab with the same roster and ratings editor as Lineups.
- **Props**: one stat across the slate with balanced line, true over / under odds and every oX.5 line.
- **Lineups**: one team at a time. Roster (who is active, where each plays, starting goalie), Player
  ratings and Team ratings. Ratings are the model's inputs, not its outputs: a player's per-game level vs an
  average opponent (attack & midfield: goals, assists, shots; SSDM / poles: GB, CT, goals; faceoff: win %
  before the matchup, GB; goalie: save %), and a team's attack / defence in goals vs an average team. Each is
  shown beside the model's value and the player's last 10 games; the projection still applies the opponent,
  context and team score on top. A saved lineup drives every page and the BOSS file. Default lineup = the PLL gameday roster when published,
  otherwise the team's last game minus players listed Out / IR or no longer on the team (the official
  current roster decides who is on a team; anyone else is a free agent).
- **Trends**: hot & cold, streaks (only runs that are rare at the player's usual rate, at lines from
  1+ to 6+ points), hit rates, matchups, milestones, team form.
- **Season** (four pages): Standings (win totals, final position), Playoffs (round odds, bracket,
  head-to-head), Player totals (season totals and league-leader odds), Season overrides (league
  overview, then per team: roster & depth chart with games and rating %, sign / trade / release, team
  strength for the regular season and playoffs), saved per season. Off season, team strength also
  moves with roster turnover since last season.
- **History**: the pre-game projections the refresh workflow saved, graded against results.
- The sidebar shows chances as percent or true (no-margin) American odds; "Custom matchup" projects any
  pairing on any date (useful off season).

## Data refresh (GitHub Actions)

`.github/workflows/refresh.yml` runs daily at 8am ET plus Thursday–Saturday at noon and 5pm ET (gameday
rosters). Off season, `pipeline/season_gate.py` limits it to one build a week. Each run:

1. downloads the current release and restores its API cache, roster history and saved projections;
2. drops the cache for games in the last 10 days, so PLL stat corrections are picked up;
3. rebuilds the warehouse (`pipeline/run_all.py`);
4. saves pre-game projections for the next week's games (`pll/history.py`);
5. packs, validates against the previous release, and publishes `bundle.tar` then `manifest.json`.

Run it by hand from Actions → **Refresh PLL data** → Run workflow.

## Setup checklist

1. **Actions secret** `PLL_BEARER_TOKEN`: the PLL stats-API token (Settings → Secrets and variables → Actions).
2. **First data release**: run the workflow once. With no previous release it builds every season
   from the API, which takes longer; later runs reuse the cache.
3. **Streamlit Community Cloud**: create two apps from this repo, one with main file
   `projections_app.py`, the other `analytics_app.py`. No secrets are needed to read the data.
4. **Saved changes that survive restarts**: on Streamlit Cloud, saved lineups, ratings and season changes
   are lost when the app restarts unless they go to a gist.
   - Create a **secret** gist at https://gist.github.com with one file named `pll_lineups.json` containing `{}`.
     The gist id is the last part of its URL.
   - Create a token at https://github.com/settings/personal-access-tokens (fine-grained; account permission
     **Gists: Read and write**, nothing else).
   - In the Projections app on share.streamlit.io: Settings → Secrets, paste
     ```toml
     gist_id = "<gist id>"
     github_token = "<token>"
     ```
   The Lineups page then shows **Saved to: shared gist**.

## Backtest on the History page

Until live pre-game projections have been graded, History shows `research/results/backtest_2026_*.parquet`
(the 2026 walk-forward from `python research/backtest.py --seasons 2026 --tag app2026`, packed to the History
format). Re-run and re-pack after a model change.

## New season

- Add the finished season's regular-season game count to `EXPECTED_REGULAR_GAMES` in
  `pipeline/build_warehouse.py` (the build checks completeness against it). Seasons are picked up
  automatically (2019 to the current year).
- Check `TEAMS` in `pll/live.py` if a franchise is added or renamed.

## Tests

```bash
python tests/check_model.py             # model invariants (probabilities, ladders, lineups, faceoffs)
python tests/check_segment_scopes.py    # regular / playoff table resolver and warehouse sums
python tests/smoke_apps.py              # renders every page of both apps; lineup override round trip
python research/backtest.py --workers 3 # full walk-forward backtest (slow); compare with research/compare.py
```

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `PLL_BEARER_TOKEN` | — | stats-API token (pipeline only) |
| `PLL_DATA_SYNC` | `1` | `0` = never replace local data with the release |
| `DATA_REPO` (or Streamlit secret `data_repo`) | `ajpayzant/PLL-Platform` | repo whose `data` release the apps read |
| `PLL_SIMS` | `10000` | simulations per game in the Projections app |
| `PLL_KEEP_DAYS` | `10` | saved lineups older than this are dropped |
| `PLL_REFRESH_DAYS` | `10` | days of recent games re-fetched each build |
