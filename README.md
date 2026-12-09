# OpenPitch

Open, live football data for the **Premier League** and the **UEFA Champions League**, modelled on
[OpenF1](https://openf1.org): every endpoint is a table, every column is a filter, history and live
data come through the same API, and a push stream carries events as they happen.

**Try it:** https://openpitch.eastus.cloudapp.azure.com (no key needed, 60 requests a minute per
client; API docs at [/docs](https://openpitch.eastus.cloudapp.azure.com/docs)). For heavy use, run your own copy.

```
python -m openpitch serve        # API + live ingestion → http://127.0.0.1:8787
python -m openpitch backfill     # every finished match of the current season
```

Open `http://127.0.0.1:8787` for the live view (shot map + event feed) and `/docs` for the
interactive API reference.

## Use it for your own analysis

The repository holds the code, not the data: you build your own database from the public sources,
on your own machine, in about an hour.

```
git clone https://github.com/omzigfrank/openpitch && cd openpitch
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e .
python -m openpitch history --from 2001-07        # ESPN results, box scores, closing odds, ~38 leagues
python -m openpitch odds-history                  # football-data.co.uk results back to 1993-94 + prices
python -m openpitch serve                         # http://127.0.0.1:8787, /docs for every table
```

Every table comes out as CSV for R, pandas or a spreadsheet:

```
curl "http://127.0.0.1:8787/v1/results?league=eng.1&season>=2012&csv=true" > epl.csv
curl "http://127.0.0.1:8787/v1/team_ratings?csv=true" > ratings.csv
```

or open the SQLite file directly (`$OPENPITCH_DATA/openpitch.db`; by default
`%LOCALAPPDATA%\openpitch\data` on Windows, `~/openpitch/data` elsewhere). Read "How accurate
the data is" under History before you rely on a column: some are one provider's count, not a fact.

**Terms.** The code is MIT-licensed. The data is not ours: it comes from ESPN, UEFA, the Premier
League, Fantasy Premier League, Open-Meteo, football-data.co.uk and bookmakers' public pages, each
under its own terms. Use it for your own analysis, and check those terms before you republish it
or use it commercially.

Bookmaker prices (`/v1/odds`, `/v1/fd_odds`) are collected because the forecasts lean on the closing
market, but the API does not serve them unless you set `OPENPITCH_PRICES=on` on your own copy.

## The OpenF1 mapping

| OpenF1 | OpenPitch | What you get |
|---|---|---|
| `meetings` / `sessions` | `/v1/matches` | 80+ fields per match: teams, score, clock, period, venue, attendance, referee and all officials, coaches, formations, pitch condition, official weather, stadium GPS, round / matchday, odds-free metadata, ids in every source (ESPN, UEFA, FPL, Premier League, Opta) |
| `drivers` | `/v1/players`, `/v1/squads`, `/v1/lineups` | Bio (DOB, height, weight, nationality), season squads with season stats, match lineups with formation slot, pitch coordinates, starter / sub status |
| `location` + `car_data` | `/v1/plays` | **Every on-ball event** (passes, touches, take-ons, tackles, aerials, clearances, shots…) with start x/y, end x/y, body part, situation, xG, xGOT. ~1,500-1,800 rows per match |
| `car_data` (speed) | `/v1/player_stats` + `/v1/player_stats_history` | UCL tracking: distance covered, top speed, sprints, high-intensity runs, accelerations, heatmaps, plus 380+ event stats per player; live time series of the key ones |
| `laps` / `intervals` | `/v1/team_stats` + `/v1/team_stats_history` | 28 ESPN + ~430 UEFA (UCL) + ~170 Premier League (EPL) team stats per match, with every live change timestamped |
| `position` | `/v1/match_state`, `/v1/standings` | Score / clock / status as a time series; league tables |
| `race_control` | `/v1/key_events` | Goals, cards, substitutions, VAR, period changes |
| `team_radio` | `/v1/commentary` | Minute-by-minute text commentary |
| `pit` | `/v1/shots` | Shots only: xG, xGOT, goal-mouth y/z, distance, body part, situation |
| `weather` | `/v1/weather` | Venue weather sampled every 10 min live, hourly for past matches (Open-Meteo) |
| (none) | `/v1/odds` | Betting lines, a new row each time a line moves (only with `OPENPITCH_PRICES=on`) |
| (none) | `/v1/fpl_players`, `/v1/fpl_live` | EPL: Fantasy PL prices, ownership, form, injury news, live bonus / BPS / ICT / xG |
| (MQTT / websocket) | `/v1/stream` | Server-Sent Events for plays, shots, key events, commentary, score/clock changes, stat changes, weather |

| (none) | `/v1/results` | **History**: every match of 38 leagues and the European cups from ESPN since August 2001, plus 55,000 games ESPN never stored taken from football-data.co.uk back to 1993-94 (~242,000 finished matches): score, shots, shots on target, corners, possession, fouls (box scores for ~113,000, patchy before 2012; a 0-0 corner, foul or possession pair from ESPN means "no data" and is stored as null), and the de-vigged closing 1X2 market for ~105,000 of them: ESPN's books from 2021-22 (EPL, UCL, UEL, big four), Pinnacle's closing line from 2012-13 for 23 domestic leagues (`mkt_source`, `mkt_pin_*`), closing over/under 2.5 from 2019-20 |
| (none) | `/v1/fd_odds` | **football-data.co.uk** rows for 204,000 domestic-league matches since 1993-94, 158,000 of them with prices (from 2000-01): Pinnacle, Bet 365 and market-average 1X2 (pre-closing, and closing from 2012-13), over/under 2.5 and Asian handicap, plus referee and box score, each linked to `results` by `match_key` (only with `OPENPITCH_PRICES=on`) |
| (none) | `/v1/team_ratings`, `/v1/team_ratings_history` | Attack / defence rating of ~1,400 clubs on one cross-league scale, refitted as results land |
| (none) | `/v1/predictions`, `/v1/predictions_history` | 20,000-run Monte Carlo forecast for every EPL / UCL match in the next 8 days, then in-play every 15 s |
| (none) | `/v1/market_probs` | **Every betting market** for those matches (spread, totals, game result, winner, double chance, draw no bet, 2 up, correct score, half time / full time, team totals, BTTS, first team to score, corners, goalscorers, assists), about 580 probabilities per match, settled on the same 20,000 simulations, with push and half-stake outcomes |
| (none) | `/v1/top_picks` | Each upcoming match's **best bet**, chosen from our probabilities alone (no prices): probability, how often it happens in a typical game of the league, the lift between them, and whether it won once the match ends; plus its best profit-to-risk bet (`value_*`) |
| (none) | `/v1/simulate`, `/v1/simulate/table`, `/v1/model`, `/v1/backtest` | On-demand simulations, the season simulator, and the model's out-of-sample record against the betting market |

`GET /v1` lists every endpoint with its current row count and field names. `GET /v1/status`
shows the ingestion loops, the live matches being tracked, and per-source health.

## Querying

Same rules as OpenF1:

```
/v1/matches?competition=ucl&season=2026&status_state=post
/v1/shots?match_key=latest&xg>=0.3
/v1/plays?match_key=401915290&type=Pass&x>=66&end_x>=83        # passes into the box
/v1/player_stats?source=uefa&stat=top_speed&order_by=-value_num&limit=20
/v1/team_stats_history?match_key=live&stat=possessionPct
/v1/weather?match_key=latest
/v1/fpl_live?event=14&bps>=30
```

* Operators: `=`, `!=`, `>`, `>=`, `<`, `<=`; comma lists on numeric fields (`team_id=359,382`); `null` (`player_id=null`).
* `match_key=latest` resolves to the most recent started match (add `competition=` to scope it); `match_key=live` to every match in progress.
* `csv=true`, `order_by=-field,field2`, `limit`, `offset`, `fields=a,b,c`.
* Responses without `limit` are capped at 50,000 rows (`X-Truncated` header).
* Stats tables are long format (`stat`, `value_num`, `value_text`) so new upstream stats appear without code changes.

### Live stream

```
curl -N "http://127.0.0.1:8787/v1/stream?topic=shots,key_events,matches&competition=epl"
```

`topic` is any of `plays, shots, key_events, commentary, matches, team_stats, player_stats, weather`.
Filter with `match_key` (incl. `live`) and `competition`; `replay=N` sends the last N buffered messages first.

## How live it is

Measured on 8 Dec 2026, UCL matchday 6:

| Data | Poll | Lag vs. real time |
|---|---|---|
| Score + match clock (UCL) | 5 s, UEFA livescore | ≈ 0–10 s (UEFA's own feed) |
| Score + match clock (EPL) | 5 s, premierleague.com fixture feed | expected seconds (to-the-second clock); not yet measured on a live EPL match |
| Play-by-play, shots, xG | 10 s, ESPN core | ≈ 60–70 s (ESPN's upstream delay; OpenPitch adds < 10 s) |
| Lineups, team + tracking stats (UCL) | 30 s | UEFA's publishing cadence |
| Player tracking stats (UCL) | 60 s | UEFA's publishing cadence |
| FPL live, PL team stats | 60 s | source cadence |
| Weather | 10 min | n/a |

The ESPN scoreboard / summary is slower (about 1–3 min). Once a faster official feed has written a
score or clock, ESPN never overwrites it with an older value.

A match becomes "hot" 45 minutes before kickoff (lineups land about an hour out) and stays hot
until 40 minutes after the final whistle. It is then finalised with one complete, non-incremental
pull from every source.

## History, running beside live

The server runs the history crawls in the same process as live ingestion, on their own loops:

| Loop | Every | Does |
|---|---|---|
| `history` | 15 min | Re-reads this and last month's scoreboards for ~35 leagues (new results feed the model). Every 6 h it also reads the next 9 months of fixtures. Fetches closing odds for newly finished matches |
| `deep_history` | 30 s | Pulls past EPL / UCL seasons in full detail (line-ups, play-by-play, box scores, UEFA tracking, weather) through the same path live matches use, newest first. Pauses while any match is live, and while the data disk has less than `OPENPITCH_MIN_FREE_GB` (default 10) free; `/v1/status` shows `deep_backfill` |
| `model` | 10 min | Refits ratings when results land, then forecasts every match in the next 8 days (20,000 runs each, with the current betting market) |
| `in_play_model` | 15 s | Re-forecasts live matches from the score, minute and red cards |

`python -m openpitch history` runs the results + odds crawl in one go (set `--from`, default 2001-07, the
first month ESPN has; it is resumable). `python -m openpitch odds-history` downloads the football-data.co.uk files
(23 leagues, every season back to 1993-94, a few minutes), removes duplicate ESPN records and links them; the `history` loop refreshes this season's
files once a day. Deep detail defaults to last season. Set `OPENPITCH_DEEP_FROM=2021` for
more, but each past UCL season adds roughly 1 GB.

## Forecasts

```
python -m openpitch simulate "Arsenal" "Chelsea" --n 20000
python -m openpitch simulate --match-key 401915285          # uses venue, leg, live score, market
python -m openpitch table epl --n 20000                     # title / top 4 / relegation odds
python -m openpitch table ucl                               # league phase: top 8 / play-off / out
GET /v1/simulate?home=Arsenal&away=Chelsea&n=20000[&neutral=true&knockout=true]
GET /v1/simulate?match_key=401915285
GET /v1/simulate/table?competition=epl&n=20000
```

**Model.** Each club has an attack and a defence rating on one scale for every league in
`results`. European matches tie the countries together, and cups and promotion tie the divisions.
The ratings come from a weighted Poisson regression (Dixon-Coles family):

* Old matches fade with a half-life.
* The target mixes real goals with expected goals: ESPN xG where there is play-by-play, otherwise
  a shots-on-target model fitted on the same data.
* Each club is pulled toward its league's average, so thinly observed clubs borrow strength.
* Home advantage is estimated per competition and switched off at neutral venues.
* Rating fits use regulation goals. Matches with extra time or penalties require a verifiable ESPN period breakdown.
* A Dixon-Coles term fixes the low-score cells.

The settings are tuned by walk-forward search on the 2022-23 season.

**Simulation.** Each of the n runs works like this:

1. Draw both clubs' strengths from the fit's uncertainty (a Laplace approximation). A club seen in
   few matches therefore gets wider outcomes.
2. Draw a scoreline.
3. In knockouts, add extra time and penalties. Second legs start from the first-leg score.
4. In-play runs start from the live score, with the goal expectation left in the match and red
   cards applied.

When bookmaker prices exist, the simulation is anchored to two de-vigged market prices:

* the 1X2, pooled with the model (log-linear, model weight set by the backtest, currently 0);
* the main goal line (over / under 2.5 or 3.5, averaged across books).

Both scoring rates and the Dixon-Coles draw term are re-solved so the simulated matches reproduce
both prices. Every other market (scorelines, spreads, alternate totals, team goals, BTTS, half time,
scorers) then follows from a goal level the market agrees with.

The goal-line anchor was added after a backtest showed it was needed. Matching the 1X2 alone left
the goal level to the model, which ran low. On 3,058 matches with closing totals since August 2025
(`python -m openpitch backtest --totals`), it implied 2.62 goals a match against 2.90 scored and
48% over 2.5 against a real 50%. Its over/under log loss was 0.699, worse than a coin flip, against
0.683 for the closing market. The best blend weight for the model was 0. Anchoring improves every
market the line does not price directly:

| Walk-forward since Aug 2025, 3,058 matches | 1X2 anchor only | 1X2 + goal line |
|---|---|---|
| Both teams to score, log loss | 0.697 | **0.681** |
| Over 1.5, log loss | 0.524 | **0.511** |
| Over 3.5, log loss | 0.620 | **0.608** |
| Home team over 1.5, log loss | 0.646 | **0.635** |
| Away team over 1.5, log loss | 0.616 | **0.609** |
| 0-0, log loss | 0.227 | **0.223** |
| Draw, log loss | 0.534 | 0.534 |

**How accurate is it?** `python -m openpitch backtest --from 2013-08 --step 14` refits the model
every two weeks from August 2013 to today (about 5 minutes) and predicts the following matches
using only data available before kickoff. It then scores those predictions against what happened
and against the de-vigged closing prices: Pinnacle's closing line where football-data.co.uk has it,
with ESPN archive prices for the UEFA cups from 2021-22. ESPN's draw records can lack quote
timestamps. The longer run is retrospective because it spans the seasons used to select settings.
Shot conversion is fitted separately from the training rows in each fold. RPS is ranked probability score, the standard for 1X2:
lower is better, and 0.0 is perfect.

| Scope (Aug 2013 to 8 Dec 2026) | Matches | Model RPS | Closing market RPS | Model log loss | Market log loss |
|---|---|---|---|---|---|
| Premier League, vs Pinnacle close | 4,770 | 0.1989 | **0.1936** | 0.968 | **0.952** |
| LaLiga, Bundesliga, Serie A, Ligue 1, vs Pinnacle close | 17,789 | 0.1992 | **0.1937** | 0.984 | **0.965** |
| All leagues with a Pinnacle close | 88,471 | 0.2059 | **0.1998** | 1.010 | **0.989** |
| Champions League (odds from 2021-22) | 1,029 | 0.1931 | **0.1847** | 0.918 | **0.891** |
| Europa League (odds from 2021-22) | 887 | 0.2009 | **0.1931** | 0.962 | **0.938** |

The closing line beat the model in every one of the 14 Premier League seasons tested (closest:
2019-20, 0.1990 vs 0.1984; widest: 2022-23, 0.2067 vs 0.1976). The model covers matches without a market price: 17,733 of the 115,201 test matches have no benchmark price,
including 1,946 of the 2,975 Champions League games. It does **not** beat the bookmakers' closing
line. On 2021-23
validation data, mixing any share of the model into the closing price made log loss worse. So the
tuned model weight is 0: when a price exists, the headline 1X2 is the de-vigged market. The
simulation then adds everything the market doesn't publish, including scorelines, totals, BTTS,
knockout progression, in-play paths, season tables and goalscorers.

To beat the close, the model would need inputs it doesn't have yet:
* team news and confirmed line-ups;
* historical shot-level xG (ESPN only has it from 2026-27);
* timing relative to the line, since early prices are softer than closing ones but ESPN keeps no
  opening price for the draw.

### Betting markets

Every forecast settles about 580 market probabilities on the **same** simulated matches, so they agree
with each other: the correct scores add up to the 1X2, BTTS fits both team totals, and so on.
Settlement is 90 minutes plus stoppage time unless the market says otherwise.

| Market (`market` field) | Selections |
|---|---|
| `game_result` | home / draw / away, 90 minutes + stoppage |
| `winner` | knockout tie: to go through (extra time and penalties simulated); otherwise the same as `game_result` |
| `winner_push_if_tied` | draw no bet: `push` = chance of the draw |
| `double_chance` | home or draw, draw or away, home or away |
| `result_2_up` | a side that leads by two at any point is paid, even if the result changes; the draw settles normally |
| `spread` | Asian handicap, home and away, −3.5 to +3.5 in quarter steps; whole lines push, quarter lines split the stake (`half_win`, `half_loss`) |
| `total` | over / under 0.5 to 6.5 in quarter steps |
| `total_goals`, `total_goals_band` | exact total 0–6, 7+; bands 0-1, 2-3, 4-6, 7+ |
| `home_total_goals`, `away_total_goals`, `home_exact_goals`, `away_exact_goals` | each team's over / under 0.5–3.5 and exact 0, 1, 2, 3+ |
| `btts` | yes / no |
| `first_team_to_score` | home / no goal / away |
| `half_time_result`, `half_time_full_time` | 1X2 at half time; all nine HT/FT pairs |
| `correct_score` | every score up to 5-5, plus other home win / draw / away win |
| `total_corners`, `home_corners`, `away_corners`, `most_corners` | over / under lines (whole lines push), most corners 3-way |
| `anytime_scorer`, `first_scorer`, `last_scorer`, `two_or_more_goals`, `hat_trick` | per player; first and last scorer also have "no goalscorer" and "own goal" |
| `to_assist`, `score_or_assist` | per player |

Each row is a probability: `p` (the bet wins in full), `push` (stake back), `half_win` and
`half_loss` (quarter lines). The bet loses with probability 1 − p − push − half_win − half_loss.

```
GET /v1/market_probs?match_key=401878743&market=spread
GET /v1/market_probs?market=anytime_scorer&order_by=-p&limit=20
GET /v1/simulate?home=Arsenal&away=Chelsea          # "markets", "players", "markets_info" in the response
python -m openpitch simulate --match-key 401878743 --markets
```

How each simulated match becomes a full story:

* **Goal times.** Each goal gets a minute on a 95-minute clock whose scoring rate rises through the
  match (the in-play model's curve). That gives half-time scores, the first team to score and 2-up.
* **Scorers and assisters.** Each goal goes to a player in proportion to his expected goals per
  appearance, and each assist to a player in proportion to his key passes per appearance.
  * Both rates are shrunk toward the average for the player's position. Outside the EPL we only see
    a club's Champions League matches, and a few headers must not turn a centre-back into a striker.
  * Before line-ups, players are weighted by how often they play. Once line-ups are out, starters
    count in full and substitutes count a third.
  * About 3% of goals are own goals, and 61% of the rest are assisted, both measured from our
    play-by-play.
  * Player markets need play-by-play (EPL, UCL) or a published line-up.
* **Corners.** A second rating model of the same form is fitted on corners won, from about 25,000
  matches.
  * Over-dispersion and the strong negative correlation between the two sides' corners (one side
    on top wins more, the other fewer) are measured from the residuals.
  * Feeds that report 0-0 corners when they have no data are treated as missing.
  * Walk-forward from August 2025 (2,683 big-league and UCL matches), against a baseline that knows
    only the league's average distribution:

    | | Corners model | League average |
    |---|---|---|
    | Total-corners log loss | **2.626** | 2.709 |
    | Over 9.5 Brier | **0.2454** | 0.2491 |
    | Mean total corners | 9.61 predicted | 9.64 actual |

    Calibration is within a few points, run with `python -m openpitch backtest --corners`.
* **In play.** Goals already scored are fixed with their real scorer, assister and minute. Only the
  rest of the match is simulated. Corners continue from the live count.

The 1X2 and the goal totals have bookmaker benchmarks (see above). Corners, scorers and timing
markets have no historical prices to test against.

### Best bets

Each upcoming match gets one best bet, chosen from its own probabilities. No bookmaker price is
used or shown, so the pick says what is likely, not what pays.

Picking the likeliest outcome would be useless: "over 1.5 goals" is 75% or more in most games. So
the best bet is, among outcomes more likely than not, the one whose probability stands furthest
above how often it happens in an average game of the same league over the last four seasons:

```
lift = p − base_rate        best bet = the eligible outcome with the largest lift, p ≥ 50%
GET /v1/top_picks?order_by=date_start                   # one per upcoming match
```

Eligible outcomes are the ones the 90-minute score settles with no push: match result, double
chance, both teams to score, and the half-goal lines of total goals, team goals and the spread.
Example: Liverpool v Porto, "Liverpool or draw" at 84% where home sides avoid defeat 68% of the time
in the Champions League, lift +16 points. When one side is favoured, "that side or the draw" often
has the largest lift, because it adds the draw to the favourite's win.

The page shows the pick on each forecast card, lists them under **Best bet for each game**, and
stars it in the match's probability view.

**Track record.** The last pre-kickoff pick for each match is kept. After full time it gets `hit`
(1 if it won) and the final score. `/v1/model` has the running `top_pick_record`: how many won,
against the average probability we gave them. If the probabilities are right, the two match. No
pick has settled yet.

### Profit-to-risk bet

The same row also carries each match's best **profit-to-risk** bet (`value_*` columns). For every
outcome a bookmaker prices (match result, double chance, the main x.5 goals line and the ±0.5
spread, from the pre-match books in ESPN's odds feed), the best price on offer is set against our
probability:

```
expected return  ev    = p × price − 1                  (per unit staked)
risk             sd    = price × √(p (1 − p))           (spread of one bet's result)
profit-to-risk   ratio = ev / sd                        best = the largest ratio
```

It is a Sharpe-style ratio: it rewards expected profit and penalises the swing, so a +5% edge at
evens beats a +10% edge on a 10/1 long shot. Prices are used in memory only: they are not stored
and the API and page never show them. Above 0 means the bet is expected to make money at that
price; expect most matches to sit slightly below 0, because books keep a margin and the forecasts
lean on the market's prices. A positive number is not proof of an edge. After full time the pick
gets `value_hit` and `value_profit` (units won or lost at the price it was picked at), and
`/v1/model` keeps the running `profit_to_risk` record.

Every table on the page sorts: click a column heading (numbers highest first, text A to Z; click
again to reverse).

## Sources

| Source | Competitions | Used for |
|---|---|---|
| ESPN (site + core APIs) | EPL, UCL | Fixtures, live state, lineups, box scores, play-by-play with coordinates + xG, commentary, odds, standings, squads |
| UEFA (match / matchstats) | UCL | Official fixtures, officials, pitch + weather condition, stadium GPS, tactical lineups, ~430 team / ~380 player stats incl. tracking |
| Premier League (pulselive) | EPL | Official fixture ids, ~170 team stats, officials, half-time score, live clock |
| Fantasy Premier League | EPL | Player prices, ownership, news, live gameweek stats incl. bonus / BPS / ICT / xG |
| Open-Meteo | both | Venue weather + geocoding |
| football-data.co.uk | 23 domestic leagues (not the UEFA cups) | Closing 1X2 from Pinnacle (2012-13 to part of 2025-26) and the market average (2019-20 on), over/under 2.5, Asian handicap, box scores, and the games ESPN never stored |

**football-data.co.uk linking.** Each league's file names are mapped to ESPN team ids from games
whose date (within a day), score and team names agree, then from games where one side is already
known. Names are mapped per country, so a club keeps its id when it changes division. A name can
map to several ids, because ESPN re-numbered some clubs (Kasimpasa is 7912 until 2015 and 6870
after). A spelling match alone is not enough: it must link at least one game, so 1990s VfB Leipzig
is not taken for RB Leipzig. Clubs ESPN never had (228, such as La Louviere or Terrassa) get their
own negative team id. Of 203,731 rows, 148,729 link to an ESPN game, 54,987 are games ESPN never
stored (everything before August 2001, plus holes such as Romania 2012-16, the Swiss league after
September 2025, 2. Bundesliga 2023-24, Scotland 2023-24), added to `results` with a negative
`match_key` and `result_source = 'football_data'`, and 15 are left out. If ESPN publishes a game
later, the link moves to ESPN's copy and the stand-in row is deleted.

**Data checks** (`openpitch/audit.py`, run before and after each link). ESPN stores some games
twice, the second copy with no box score and often a wrong score: most of the 2009-10 and 2010-11
Premier League appears twice (Everton 3-0 Blackburn on 20 Sep 2009 is also stored as 1-2). Records
of the same league and teams within a day are one game; the copy football-data's score agrees with
is kept, and the others (1,809) move to `results_rejected`. ESPN also keeps some past games as
scheduled, postponed or abandoned with no score where football-data has them played; those 156
records move there too. The history crawl never re-adds a rejected key.

**Cross-checked against a third source on 8 Dec 2026.** An independent review compared ESPN and
football-data with two open datasets, engsoccerdata and openfootball, and found faults that are now
fixed:

* football-data redirects a missing season file to another league's: the 1993-96 Segunda División
  files were copies of La Liga, and Portugal 1993-94 was La Liga too (1,602 fake games, removed).
  The fetcher now treats a redirect as a missing file and checks each row's division.
* Greece 2000-01 to 2004-05 uses different column names and had parsed to nothing (1,142 games,
  added).
* ESPN shows 0-0, a partial score, or a penalty shoot-out added to the score for some games. Where
  football-data and a third source agree on another score, that score is used (131 games), and the
  rest of ESPN's batch of 2009-14 Champions League qualifiers is fixed from engsoccerdata.
* Awarded results are marked `status = 'STATUS_AWARDED'` (6 games) and left out of model training.
* 37 games where the sources disagree and nothing settles it keep ESPN's score with a `note`
  starting `disputed:`. Five more duplicate records were removed, and Real Valladolid's 2010-12
  Segunda seasons were filed under its reserve side.
* ESPN writes 0 for a stat it lacks. Possession with a 0 on either side (2,149 games) is now blank,
  and where one side shows 0 shots, shots on target, corners or fouls but football-data has a real
  figure, football-data's figures are used (about 3,100 games).

Every fix is listed with its evidence in `openpitch/data/score_corrections.csv`, applied by
`audit.apply_corrections` after each history load, so it survives a re-download.

After the fixes, where both sources have the game the score agrees for 148,696 of 148,728 (99.98%).
Of the 32 that differ, 28 are flagged disputes and most of the rest are extra-time games where one
source gives the 90-minute score. Corners agree exactly for 96.7% of shared box scores. Shots agree
exactly for only 68% (87% in the EPL), because providers count blocked shots differently, so treat
shot counts as one provider's count. Pinnacle's closing home-win price averages 43.92% and home teams
won 43.99%, so the prices are calibrated and no result leaked into them. The site states no licence
for its CSVs: ask its owner before redistributing them.

Cross-source identity: ESPN ids are canonical (`match_key`, `team_id`, `player_id`). UEFA, FPL and
Premier League fixtures are linked by kickoff time plus team-name similarity. That builds a
persistent team map, so later links match ids exactly. Players are linked by shirt number within
the match (UEFA) or by name within the team (FPL).

These are public, unauthenticated JSON endpoints that the publishers' own websites use. They are
not official APIs and carry no service guarantee. Check each publisher's terms before you
redistribute the data or run this commercially.

## Sharing it: API keys and hosting

Access mode is set with `OPENPITCH_AUTH` (or `serve --auth`):

| Mode | Who can call `/v1/*` | Limits |
|---|---|---|
| `off` (default) | anyone who can reach the port | none (personal / local use) |
| `keys` | holders of a key you issued | per key: requests/min (default 120), requests/day (default 50,000), concurrent streams (default 3) |
| `open` | anyone | per client IP: 60/min, 10,000/day |

Keys go in the `X-API-Key` header, as `Authorization: Bearer op_...`, or as `?api_key=` (browser
`EventSource` can't send headers). Every response carries `X-RateLimit-Remaining` and
`X-Quota-Remaining-Today`. Over a limit, the API returns `429` with `Retry-After`. `/`, `/docs` and
`/health` stay open, and the landing page asks visitors for their key.

```
openpitch keys create --name "Alice" --contact alice@example.com [--rpm 300 --daily 100000 --streams 5]
openpitch keys list                 # usage per key (requests, last used)
openpitch keys revoke op_AbCdEfGh   # takes effect within 10 s
```

Keys are stored as SHA-256 hashes and the full key is printed only once. Usage is aggregated per
key, per day, per endpoint in the `api_usage` table. Neither table is reachable through the API.

**Hosting**: `deploy/docker-compose.yml` runs OpenPitch behind Caddy with automatic HTTPS.
`deploy/azure-vm.ps1 -DnsLabel <name>` provisions one Ubuntu VM (Standard_B1ms with 2 GB and a 32 GB disk, about $21/month
retail in eastus including disk and IP) and starts the stack plus a season backfill, or, with `-DbSnapshot <file.db.gz>`, starts from a copy of an existing database instead of downloading the history again. You get
`https://<name>.eastus.cloudapp.azure.com`, with SSH open only to the deploying machine's IP. A
VM (not Container Apps / App Service) because SQLite needs a local disk: the network shares
those services mount break SQLite locking. Run one instance. Ingestion and the live stream
share a process.

## Running it

* Python 3.11+. `pip install -e .` (deps: fastapi, uvicorn, httpx, orjson, numpy, scipy).
* Data lives in `%LOCALAPPDATA%\openpitch\data\openpitch.db` on Windows or `~/openpitch/data` elsewhere
  (SQLite, WAL); keep it off synced folders such as OneDrive or Dropbox. Override with `OPENPITCH_DATA` or `OPENPITCH_DB`.
* Env: `OPENPITCH_PORT` (8787), `OPENPITCH_HOST`, `OPENPITCH_POLL_LIVE` (10), `OPENPITCH_POLL_UEFA_TEAM` (30),
  `OPENPITCH_POLL_UEFA_PLAYER` (60), `OPENPITCH_POLL_FPL` (60), `OPENPITCH_POLL_PL` (60), `OPENPITCH_POLL_WEATHER` (600).
* `python -m openpitch backfill --season 2025` pulls a previous season. `--comp epl` scopes it,
  and `--limit N` is good for testing.
* `python -m openpitch serve --no-engine` serves a read-only API over an existing database.
* `Dockerfile` included for hosting. The process is both the API and the ingester, so run a single replica.

Volume: a fully pulled match is about 1,700 plays, ~1,000 team-stat rows and ~18,000 player-stat
rows (UCL). A season of both competitions is roughly 1–2 GB of SQLite.
