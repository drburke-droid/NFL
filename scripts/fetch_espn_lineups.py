"""Every team's weekly lineup with ESPN's projection and the actual score for each player.

    python scripts/fetch_espn_lineups.py                     (every season in outputs/espn_history.json)
    python scripts/fetch_espn_lineups.py <leagueId> 2022 2026

For each season and scoring period, ESPN's boxscore (view=mMatchupScore + mMatchup with
scoringPeriodId) lists each team's roster that week: the lineup slot the manager used, and per
player the projected (statSourceId 1) and actual (statSourceId 0) fantasy points for that week.

-> outputs/espn_lineups.json {"seasons": {year: {week: [{team_id, owner_id, players: [[name, pos,
   slot, proj, actual, eligible_slots], ...]}]}}}. scripts/projection_study.py analyses it.
"""
import json, os, sys, time
import requests

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from fetch_espn_history import cookies, BASE  # noqa: E402

LEAGUE_ID = 1211359110
args = sys.argv[1:]
if args and len(args[0]) >= 7 and args[0].isdigit():
    LEAGUE_ID = int(args.pop(0))
OUT = os.path.join(ROOT, "outputs", "espn_lineups.json")
HIST = os.path.join(ROOT, "outputs", "espn_history.json")
POS = {1: "QB", 2: "RB", 3: "WR", 4: "TE", 5: "K", 16: "DST"}


def week(year, w, ck):
    for attempt in range(3):
        try:
            r = requests.get(f"{BASE}/seasons/{year}/segments/0/leagues/{LEAGUE_ID}",
                             params=[("view", "mMatchupScore"), ("view", "mMatchup"), ("view", "mTeam"),
                                     ("scoringPeriodId", str(w))],
                             cookies=ck, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
            return r.json() if r.status_code == 200 else None
        except requests.RequestException:
            time.sleep(3 + 3 * attempt)
    return None


def points(player, w, source):
    for s in player.get("stats") or []:
        if s.get("scoringPeriodId") == w and s.get("statSourceId") == source and s.get("statSplitTypeId", 1) == 1:
            return s.get("appliedTotal")
    return None


def main():
    s2, swid = cookies()
    if not s2 or not swid:
        print("No ESPN cookies."); sys.exit(1)
    ck = {"espn_s2": s2, "SWID": swid}
    hist = json.load(open(HIST))["seasons"] if os.path.exists(HIST) else {}
    years = [int(a) for a in args] if args else sorted(int(y) for y in hist)
    if len(years) == 2 and years[1] - years[0] > 1:
        years = list(range(years[0], years[1] + 1))
    out = json.load(open(OUT)) if os.path.exists(OUT) else {"seasons": {}}
    for y in years:
        games = (hist.get(str(y)) or {}).get("games") or []
        periods = sorted({g["period"] for g in games if g.get("winner") not in (None, "UNDECIDED")}) or list(range(1, 18))
        season = out["seasons"].setdefault(str(y), {})
        for w in periods:
            d = week(y, w, ck)
            if not d:
                print(f"  {y} wk {w}: no data"); continue
            owner = {t["id"]: (t.get("owners") or [None])[0] for t in d.get("teams", [])}
            teams = []
            for m in d.get("schedule", []):
                if m.get("matchupPeriodId") != w:
                    continue
                for side in ("home", "away"):
                    t = m.get(side) or {}
                    roster = (t.get("rosterForCurrentScoringPeriod") or t.get("rosterForMatchupPeriod") or {}).get("entries") or []
                    if not roster:
                        continue
                    ps = []
                    for e in roster:
                        pl = (e.get("playerPoolEntry") or {}).get("player") or {}
                        ps.append([pl.get("fullName"), POS.get(pl.get("defaultPositionId"), "?"), e.get("lineupSlotId"),
                                   points(pl, w, 1), points(pl, w, 0), pl.get("eligibleSlots") or []])
                    teams.append({"team_id": t.get("teamId"), "owner_id": owner.get(t.get("teamId")),
                                  "players": ps})
            season[str(w)] = teams
            n = sum(len(t["players"]) for t in teams)
            print(f"  {y} wk {w}: {len(teams)} teams, {n} roster spots, "
                  f"{sum(1 for t in teams for p in t['players'] if p[3] is not None)} with projections")
            time.sleep(0.3)
    json.dump(out, open(OUT, "w"), separators=(",", ":"))
    print(f"Saved {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
