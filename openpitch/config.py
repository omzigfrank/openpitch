"""Competitions and polling cadence."""
import os

COMPETITIONS = {
    "epl": {
        "name": "English Premier League",
        "espn_slug": "eng.1",
        "espn_slugs": ["eng.1"],
        "pl_comp_id": 1,          # footballapi.pulselive.com competition id
        "fpl": True,              # fantasy.premierleague.com covers it
        "uefa_competition_id": None,
        "season_start_month": 8,
    },
    "ucl": {
        "name": "UEFA Champions League",
        "espn_slug": "uefa.champions",
        "espn_slugs": ["uefa.champions", "uefa.champions_qual"],  # league phase + knockouts, qualifying rounds
        "pl_comp_id": None,
        "fpl": False,
        "uefa_competition_id": 1,  # match.uefa.com competitionId
        "season_start_month": 6,   # qualifying starts in July
    },
}


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


# seconds between polls
POLL = {
    "discovery": env_int("OPENPITCH_POLL_DISCOVERY", 300),     # scoreboards, find upcoming/live matches
    "live_summary": env_int("OPENPITCH_POLL_LIVE", 10),         # ESPN summary + play-by-play for live matches
    "uefa_team": env_int("OPENPITCH_POLL_UEFA_TEAM", 30),       # UEFA lineups + team stats (tracking)
    "uefa_player": env_int("OPENPITCH_POLL_UEFA_PLAYER", 60),   # UEFA player stats (3-4 MB per match)
    "fpl_live": env_int("OPENPITCH_POLL_FPL", 60),
    "pl_stats": env_int("OPENPITCH_POLL_PL", 60),
    "weather": env_int("OPENPITCH_POLL_WEATHER", 600),
    "standings": env_int("OPENPITCH_POLL_STANDINGS", 900),
    "daily": 6 * 3600,                                          # squads, FPL players
}

# a match is "hot" (polled at live cadence) from this long before kickoff ...
HOT_BEFORE_KICKOFF = 45 * 60
# ... until this long after full time (late stat corrections, final tracking numbers)
HOT_AFTER_FULLTIME = 40 * 60

USER_AGENT = os.environ.get(
    "OPENPITCH_UA",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36 openpitch/0.1",
)

# player stats kept as a live time series (the OpenF1 car_data analogue)
PLAYER_HISTORY_STATS = {
    # UEFA tracking + event stats
    "distance_covered", "top_speed", "sprints", "distance_covered_in_sprinting",
    "distance_covered_in_high_intensity_running", "high_intensity_runs", "accelerations",
    "passes_attempted", "passes_completed", "goals", "assists", "attempts", "attempts_on_target",
    "ball_possession", "recovered_ball", "tackles", "fouls_committed", "big_chance",
    # ESPN box score
    "totalShots", "shotsOnTarget", "totalGoals", "goalAssists", "foulsCommitted", "saves",
    # FPL
    "bps", "bonus", "total_points", "expected_goals", "expected_assists", "influence", "creativity", "threat",
}
