"""Data checks that repair what they can prove and report the rest.

dedupe_results: ESPN sometimes stores one game under two match keys (most of the 2009-10 and 2010-11 Premier
League appears twice; the second copy, keys 678000+, has no box score and often a wrong score: Everton 3-0
Blackburn on 20 Sep 2009 is also stored as 1-2). Records of the same league, home and away team within a day of
each other are one game. The kept record is the one football-data.co.uk's score agrees with, then the one with a
box score, then the lower key; the others move to results_rejected.

retire_unplayed_records: ESPN keeps some past games as scheduled, postponed or abandoned with no score while
football-data.co.uk has the game played that day with a score (sui.1 Thun v Basel 28 Jul 2013 is "scheduled" at
ESPN, 3-2 at football-data). The football-data stand-in row is the game; the empty ESPN record moves to
results_rejected so the pair is not listed twice.
"""
from __future__ import annotations

import csv
import logging
from collections import defaultdict
from datetime import date
from pathlib import Path

from . import db

log = logging.getLogger("openpitch.audit")


def _day(iso: str) -> int:
    return date.fromisoformat(iso[:10]).toordinal()


def dedupe_results(log_fn=log.info) -> dict:
    db.init()
    rows = db.query("SELECT match_key, league, date, home_team_id, away_team_id, home_goals, away_goals, home_shots, "
                    "completed FROM results WHERE match_key>0 AND home_team_id IS NOT NULL AND away_team_id IS NOT NULL")
    fd = defaultdict(set)
    for r in db.query("SELECT match_key, home_goals, away_goals FROM fd_odds "
                      "WHERE match_key IS NOT NULL AND home_goals IS NOT NULL AND away_goals IS NOT NULL"):
        fd[r["match_key"]].add((r["home_goals"], r["away_goals"]))
    groups = defaultdict(list)
    for r in rows:
        groups[(r["league"], r["home_team_id"], r["away_team_id"])].append(r)
    rejected, by_league = [], defaultdict(int)
    for key, rs in groups.items():
        if len(rs) < 2:
            continue
        rs.sort(key=lambda r: r["date"])
        clusters, cur = [], [rs[0]]
        for r in rs[1:]:
            if _day(r["date"]) - _day(cur[-1]["date"]) <= 1:
                cur.append(r)
            else:
                clusters.append(cur)
                cur = [r]
        clusters.append(cur)
        for c in clusters:
            if len(c) < 2:
                continue

            # Only use independent scores linked to this fixture cluster.
            scores = set().union(*(fd[r["match_key"]] for r in c))
            def agrees(r):
                return len(scores) == 1 and (r["home_goals"], r["away_goals"]) in scores
            keep = min(c, key=lambda r: (not r["completed"], not agrees(r), r["home_shots"] is None, r["match_key"]))
            for r in c:
                if r is not keep:
                    rejected.append({"match_key": r["match_key"], "kept_key": keep["match_key"], "league": r["league"],
                                     "date": r["date"], "score": f"{r['home_goals']}-{r['away_goals']}",
                                     "kept_score": f"{keep['home_goals']}-{keep['away_goals']}",
                                     "reason": "same league, teams and day as kept_key", "rejected_at": db.now_iso()})
                    by_league[r["league"]] += 1
    if rejected:
        db.upsert("results_rejected", rejected, merge=False)
        with db.writer() as conn:
            conn.executemany("DELETE FROM results WHERE match_key=?", [(r["match_key"],) for r in rejected])
            conn.executemany("UPDATE fd_odds SET match_key=NULL WHERE match_key=?", [(r["match_key"],) for r in rejected])
    out = {"rejected": len(rejected), "by_league": dict(by_league),
           "wrong_score_copies": sum(r["score"] != r["kept_score"] for r in rejected)}
    log_fn(f"dedupe: {out}")
    return out


def retire_unplayed_records(log_fn=log.info, settle_days: int = 3) -> dict:
    db.init()
    cutoff = date.fromordinal(date.today().toordinal() - settle_days).isoformat()
    fd_rows = defaultdict(list)
    for r in db.query("SELECT match_key, league, date, home_team_id, away_team_id, home_goals, away_goals FROM results "
                      "WHERE match_key<0 AND home_goals IS NOT NULL"):
        fd_rows[(r["league"], r["home_team_id"], r["away_team_id"])].append(r)
    rejected, statuses = [], defaultdict(int)
    for r in db.query("SELECT match_key, league, date, home_team_id, away_team_id, status FROM results "
                      "WHERE match_key>0 AND completed=0 AND date<?", (cutoff,)):
        d = _day(r["date"])
        twin = next((f for f in fd_rows.get((r["league"], r["home_team_id"], r["away_team_id"]), [])
                     if abs(_day(f["date"]) - d) <= 1), None)
        if twin:
            rejected.append({"match_key": r["match_key"], "kept_key": twin["match_key"], "league": r["league"],
                             "date": r["date"], "score": None, "kept_score": f"{twin['home_goals']}-{twin['away_goals']}",
                             "reason": f"ESPN {r['status']} with no score; football-data has the game played",
                             "rejected_at": db.now_iso()})
            statuses[r["status"]] += 1
    if rejected:
        db.upsert("results_rejected", rejected, merge=False)
        with db.writer() as conn:
            conn.executemany("DELETE FROM results WHERE match_key=?", [(r["match_key"],) for r in rejected])
    out = {"retired": len(rejected), "by_status": dict(statuses)}
    log_fn(f"unplayed ESPN records: {out}")
    return out


# ------------------------------------------------------------------ hand-checked corrections
CORRECTIONS = Path(__file__).with_name("data") / "score_corrections.csv"
# ESPN filed Real Valladolid's 2010-11 and 2011-12 Segunda seasons under its reserve side's id
TEAM_FIXES = [("esp.2", (2010, 2011), 17835, 95, "Real Valladolid")]


def _winner(h: int, a: int) -> str:
    return "home" if h > a else "away" if a > h else "draw"


def apply_corrections(log_fn=log.info) -> dict:
    """Apply data/score_corrections.csv (built from a three-source cross-check) and known data faults.

    corrected: ESPN's score is wrong and two other sources agree on the one we write.
    awarded:   the official result was awarded; it is kept out of model training.
    disputed:  sources disagree and nothing settles it; the score stays, flagged in `note`.
    duplicate: a second record of a game kept under another key; removed.
    """
    db.init()
    with CORRECTIONS.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = defaultdict(int)
    dups = {int(r["match_key"]): r["evidence"] for r in rows if r["note"] == "duplicate"}
    gone = [{"match_key": x["match_key"], "kept_key": None, "league": x["league"], "date": x["date"],
             "score": f"{x['home_goals']}-{x['away_goals']}", "kept_score": None, "reason": dups[x["match_key"]],
             "rejected_at": db.now_iso()}
            for x in db.query("SELECT match_key, league, date, home_goals, away_goals FROM results WHERE match_key IN "
                              f"({','.join('?' * len(dups))})", tuple(dups))] if dups else []
    if gone:
        db.upsert("results_rejected", gone, merge=False)
    out["duplicate"] = len(gone)
    with db.writer() as conn:
        for g in gone:
            conn.execute("DELETE FROM results WHERE match_key=?", (g["match_key"],))
            conn.execute("UPDATE fd_odds SET match_key=NULL WHERE match_key=?", (g["match_key"],))
        for r in rows:
            mk, note = int(r["match_key"]), r["note"]
            if note == "duplicate":
                continue
            text = f"{note}: {r['evidence']}"
            if note == "disputed":
                n = conn.execute("UPDATE results SET note=? WHERE match_key=? AND (note IS NULL OR note!=?)",
                                 (text, mk, text)).rowcount
            else:
                h, a = int(r["home_goals"]), int(r["away_goals"])
                # a penalty shoot-out decides the winner, not the score: leave that game's winner alone
                n = conn.execute(
                    "UPDATE results SET home_goals=?, away_goals=?, winner=CASE WHEN penalties=1 THEN winner ELSE ? END, "
                    "note=?, result_source=?, status=CASE WHEN ?='awarded' THEN 'STATUS_AWARDED' WHEN status='STATUS_AWARDED' THEN 'STATUS_FULL_TIME' "
                    "ELSE status END, "
                    "home_goals_90=NULL, away_goals_90=NULL "
                    "WHERE match_key=? AND (home_goals IS NOT ? OR away_goals IS NOT ? OR note IS NOT ?)",
                    (h, a, _winner(h, a), text, f"correction:{note}", note, mk, h, a, text)).rowcount
            out[note] += n
        for league, seasons, bad, good, name in TEAM_FIXES:
            q = ",".join("?" * len(seasons))
            for side in ("home", "away"):
                out["team_fixed"] += conn.execute(
                    f"UPDATE results SET {side}_team_id=?, {side}_team_name=? WHERE league=? AND season IN ({q}) "
                    f"AND {side}_team_id=?", (good, name, league, *seasons, bad)).rowcount
        # ESPN writes 0 (or 100/0) possession for games it has no possession figure for: no side has 0%
        out["fake_possession"] = conn.execute(
            "UPDATE results SET home_possession=NULL, away_possession=NULL WHERE home_possession=0 OR away_possession=0"
        ).rowcount
        for k in ("shots", "corners", "fouls"):                 # 0-0 is "not recorded", never a real figure
            out[f"blank_{k}"] = conn.execute(
                f"UPDATE results SET home_{k}=NULL, away_{k}=NULL WHERE home_{k}=0 AND away_{k}=0").rowcount
        for k in ("shots", "sot", "corners", "fouls"):
            # one side 0 where the linked football-data row has a real figure for it: ESPN lost that side's count
            fd = (f"SELECT {{col}} FROM fd_odds f WHERE f.match_key=results.match_key AND f.home_{k} IS NOT NULL "
                  f"AND f.away_{k} IS NOT NULL LIMIT 1")
            out[f"one_side_{k}"] = conn.execute(
                f"UPDATE results SET home_{k}=({fd.format(col='home_' + k)}), away_{k}=({fd.format(col='away_' + k)}) "
                f"WHERE (home_{k}=0) != (away_{k}=0) AND EXISTS (SELECT 1 FROM fd_odds f WHERE "
                f"f.match_key=results.match_key AND ((results.home_{k}=0 AND f.home_{k}>0) OR "
                f"(results.away_{k}=0 AND f.away_{k}>0)))").rowcount
    out = dict(out)
    log_fn(f"corrections applied: {out}")
    return out
