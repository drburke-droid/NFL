"""Pull the league's whole ESPN history: every season ESPN still has, every team and every game.

    python scripts/fetch_espn_history.py                  (probes 2005 through this season)
    python scripts/fetch_espn_history.py <leagueId> 2010 2026

ESPN serves 2018 on at /seasons/{year}/segments/0/leagues/{id}; earlier seasons only through
/leagueHistory/{id}?seasonId={year}, which returns a one-item list. Both are tried, so the pull goes
as far back as the league exists. Owners are keyed by their ESPN member id (a GUID), which survives
team renames; the display name is kept for reading.

-> outputs/espn_history.json  {"league_id", "pulled", "seasons": {year: {"teams": [...], "games": [...],
   "settings": {...}}}}. scripts/league_history.py turns it into all-time tables.
Same auth as the other ESPN pulls (ESPN_S2 / ESPN_SWID env, or data/espn_cookies.json).
"""
import json, os, sys, time
from datetime import datetime, timezone
import requests

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
LEAGUE_ID = 1211359110
args = sys.argv[1:]
if args and len(args[0]) >= 7 and args[0].isdigit():
    LEAGUE_ID = int(args.pop(0))
FIRST, LAST = (int(args[0]), int(args[1])) if len(args) >= 2 else (2005, datetime.now().year)
OUT = os.path.join(ROOT, "outputs", "espn_history.json")
BASE = "https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl"
VIEWS = [("view", "mTeam"), ("view", "mMatchupScore"), ("view", "mSettings"), ("view", "mStandings")]


def cookies():
    s2, swid = os.environ.get("ESPN_S2"), os.environ.get("ESPN_SWID")
    f = os.path.join(ROOT, "data", "espn_cookies.json")
    if (not s2 or not swid) and os.path.exists(f):
        d = json.load(open(f)); s2 = s2 or d.get("espn_s2"); swid = swid or d.get("SWID") or d.get("swid")
    return s2, swid


def get(url, params, ck):
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, cookies=ck, timeout=40, headers={"User-Agent": "Mozilla/5.0"})
            return r
        except requests.RequestException as ex:
            print(f"    retry ({ex})"); time.sleep(2 + 3 * attempt)
    return None


def fetch_season(year, ck):
    """The raw league JSON for a season, or None if ESPN has nothing for it."""
    r = get(f"{BASE}/seasons/{year}/segments/0/leagues/{LEAGUE_ID}", VIEWS, ck)
    if r is not None and r.status_code == 200:
        d = r.json()
        if d.get("teams"):
            return d, "seasons"
    r = get(f"{BASE}/leagueHistory/{LEAGUE_ID}", VIEWS + [("seasonId", str(year))], ck)
    if r is not None and r.status_code == 200:
        d = r.json()
        if isinstance(d, list) and d and d[0].get("teams"):
            return d[0], "leagueHistory"
    return None, (r.status_code if r is not None else "error")


def parse(d, year):
    members = {m.get("id"): (m.get("displayName") or f"{m.get('firstName', '')} {m.get('lastName', '')}".strip())
               for m in d.get("members", []) or []}
    real = {m.get("id"): f"{m.get('firstName', '') or ''} {m.get('lastName', '') or ''}".strip() or None
            for m in d.get("members", []) or []}
    teams = []
    for t in d.get("teams", []):
        rec = (t.get("record") or {}).get("overall") or {}
        owners = [o for o in (t.get("owners") or []) if o]
        teams.append({
            "team_id": t.get("id"),
            "name": (t.get("name") or f"{t.get('location', '')} {t.get('nickname', '')}").strip(),
            "owner_id": owners[0] if owners else None,
            "owner": members.get(owners[0]) if owners else None,
            "owner_name": real.get(owners[0]) if owners else None,
            "co_owners": [members.get(o) for o in owners[1:]],
            "wins": rec.get("wins"), "losses": rec.get("losses"), "ties": rec.get("ties"),
            "points_for": rec.get("pointsFor"), "points_against": rec.get("pointsAgainst"),
            "streak": f"{rec.get('streakType', '')} {rec.get('streakLength', '')}".strip(),
            "playoff_seed": t.get("playoffSeed"), "final_rank": t.get("rankCalculatedFinal") or t.get("rankFinal"),
            "moves": (t.get("transactionCounter") or {}).get("acquisitions"),
            "trades": (t.get("transactionCounter") or {}).get("trades"),
        })
    games = []
    for m in d.get("schedule", []) or []:
        h, a = m.get("home") or {}, m.get("away") or {}
        games.append({"period": m.get("matchupPeriodId"), "home": h.get("teamId"), "away": a.get("teamId"),
                      "home_pts": h.get("totalPoints"), "away_pts": a.get("totalPoints"),
                      "winner": m.get("winner"), "tier": m.get("playoffTierType") or "NONE"})
    st = (d.get("settings") or {}).get("scheduleSettings") or {}
    settings = {"name": (d.get("settings") or {}).get("name"), "size": len(teams),
                "regular_season_periods": st.get("matchupPeriodCount"), "playoff_teams": st.get("playoffTeamCount")}
    return {"teams": teams, "games": games, "settings": settings}


def main():
    s2, swid = cookies()
    if not s2 or not swid:
        print("No ESPN cookies. Set ESPN_S2/ESPN_SWID (repo Secrets) or data/espn_cookies.json."); sys.exit(1)
    ck = {"espn_s2": s2, "SWID": swid}
    out = {"league_id": LEAGUE_ID, "pulled": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "seasons": {}}
    if os.path.exists(OUT):                      # never lose a season a later pull can't reach
        out["seasons"] = json.load(open(OUT)).get("seasons", {})
    for year in range(FIRST, LAST + 1):
        d, how = fetch_season(year, ck)
        if d is None:
            print(f"  {year}: nothing ({how})"); continue
        s = parse(d, year); s["source"] = how
        out["seasons"][str(year)] = s
        done = sum(1 for g in s["games"] if g["winner"] not in (None, "UNDECIDED"))
        print(f"  {year}: {s['settings']['name']!r}, {len(s['teams'])} teams, {done}/{len(s['games'])} games decided ({how})")
    if not out["seasons"]:
        print("No seasons pulled."); sys.exit(1)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"Saved {os.path.relpath(OUT, ROOT)}: seasons {', '.join(sorted(out['seasons']))}")


if __name__ == "__main__":
    main()
