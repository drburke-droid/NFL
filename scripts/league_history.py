"""All-time tables for the ESPN league: records, titles, points, luck, head-to-head, single-game marks.

    python scripts/league_history.py            -> outputs/league_history.json + .md, and a summary printed

Reads outputs/espn_history.json (scripts/fetch_espn_history.py). Without it, falls back to the
2023-on season files the simulator pulls (outputs/espn_league_state_{year}.json).

Owners are followed by ESPN member id, so a renamed team stays with its owner.
Regular season and playoffs are kept apart: ESPN's "record" is the regular season, and the title
is decided in the winners' bracket. Consolation games count for nothing.

All-play record: every regular-season week, each team's score against every other team's that week.
It is the record a team would have had with an average schedule; actual win% minus all-play win%
is schedule luck.
"""
import glob, json, os, re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "outputs", "espn_history.json")
OUT_JSON = os.path.join(ROOT, "outputs", "league_history.json")
OUT_MD = os.path.join(ROOT, "outputs", "league_history.md")
OUT_JS = os.path.join(ROOT, "docs", "history_data.js")


def load():
    if os.path.exists(SRC):
        return json.load(open(SRC))["seasons"]
    seasons = {}
    st = os.path.join(ROOT, "outputs", "espn_standings.json")     # final ranks, 2023-25
    final = {(str(r["season"]), r["team_id"]): r.get("rank_final") for r in (json.load(open(st)) if os.path.exists(st) else [])}
    for f in sorted(glob.glob(os.path.join(ROOT, "outputs", "espn_league_state_*.json"))):
        y = re.search(r"_(\d{4})\.json$", f)
        if not y:
            continue
        d = json.load(open(f))
        seasons[y.group(1)] = {
            "teams": [{"team_id": t["team_id"], "name": t["name"], "owner_id": t.get("owner"), "owner": t.get("owner"),
                       "wins": t.get("wins"), "losses": t.get("losses"), "ties": t.get("ties"),
                       "points_for": t.get("points_for"), "points_against": t.get("points_against"),
                       "playoff_seed": t.get("playoff_seed"), "final_rank": final.get((y.group(1), t["team_id"]))} for t in d["teams"]],
            "games": [{"period": g["matchup_period"], "home": g["home_team_id"], "away": g.get("away_team_id"),
                       "home_pts": g.get("home_points"), "away_pts": g.get("away_points"),
                       "winner": g.get("winner"), "tier": g.get("playoff_tier") or "NONE"} for g in d["games"]],
            "settings": {"size": d.get("size"), "playoff_teams": (d.get("schedule_settings") or {}).get("playoff_team_count"),
                         "regular_season_periods": (d.get("schedule_settings") or {}).get("matchup_periods")}}
    return seasons


def build(seasons):
    name = {}                                  # owner key -> latest display name
    owner_of = {}                              # (season, team_id) -> owner key
    team_name = {}
    for y in sorted(seasons):
        for t in seasons[y]["teams"]:
            k = t.get("owner_id") or t.get("owner") or f"team{t['team_id']}"
            owner_of[(y, t["team_id"])] = k
            name[k] = t.get("owner_name") or t.get("owner") or name.get(k) or k
            team_name[(y, t["team_id"])] = t["name"]
    O = defaultdict(lambda: defaultdict(float))
    h2h = defaultdict(lambda: [0, 0, 0])      # (a, b) -> a's W, L, T against b
    weekly = []                                # every regular-season team score
    games_out = []
    season_rows = []
    for y in sorted(seasons):
        s = seasons[y]
        reg_n = s["settings"].get("regular_season_periods")
        decided = [g for g in s["games"] if g.get("winner") not in (None, "UNDECIDED") and g.get("away") is not None]
        reg = [g for g in decided if g["tier"] == "NONE" and (reg_n is None or g["period"] <= reg_n)]
        po = [g for g in decided if g["tier"] == "WINNERS_BRACKET"]
        # winners' bracket: who reached it, who won its last game
        po_teams = {g["home"] for g in po} | {g["away"] for g in po}
        for g in s["games"]:                   # a first-round bye shows up as a bracket game with no opponent
            if g["tier"] == "WINNERS_BRACKET":
                po_teams.add(g["home"])
        final = None
        if po:
            last = max(g["period"] for g in po)
            fin = [g for g in po if g["period"] == last]
            if len(fin) == 1 and all(x["period"] < last for x in po if x is not fin[0]):
                final = fin[0]
        champ = runner = None
        if final and final["winner"] in ("HOME", "AWAY"):
            champ = final["home"] if final["winner"] == "HOME" else final["away"]
            runner = final["away"] if final["winner"] == "HOME" else final["home"]
        for t in s["teams"]:                   # ESPN's final rank wins where it has one
            if t.get("final_rank") == 1:
                champ = t["team_id"]
            elif t.get("final_rank") == 2:
                runner = t["team_id"]
        complete = bool(champ) and not any(g.get("winner") == "UNDECIDED" for g in s["games"]
                                           if g["tier"] == "WINNERS_BRACKET" and g.get("away") is not None)
        # all-play, regular season
        by_period = defaultdict(list)
        for g in reg:
            by_period[g["period"]] += [(g["home"], g["home_pts"]), (g["away"], g["away_pts"])]
        allplay = defaultdict(lambda: [0, 0, 0])
        for p, xs in by_period.items():
            for tid, pts in xs:
                for tid2, pts2 in xs:
                    if tid2 == tid:
                        continue
                    allplay[tid][0 if pts > pts2 else 1 if pts < pts2 else 2] += 1
                weekly.append({"season": int(y), "period": p, "owner": owner_of[(y, tid)], "team": team_name[(y, tid)], "pts": pts})
        rec = defaultdict(lambda: [0, 0, 0, 0.0, 0.0])
        for g in reg:
            for me, them, mp, tp, win in ((g["home"], g["away"], g["home_pts"], g["away_pts"], "HOME"),
                                          (g["away"], g["home"], g["away_pts"], g["home_pts"], "AWAY")):
                r = rec[me]
                r[0 if g["winner"] == win else 2 if g["winner"] == "TIE" else 1] += 1
                r[3] += mp or 0; r[4] += tp or 0
                a, b = owner_of[(y, me)], owner_of[(y, them)]
                h2h[(a, b)][0 if g["winner"] == win else 2 if g["winner"] == "TIE" else 1] += 1
            games_out.append({"season": int(y), "period": g["period"], "playoff": False,
                              "a": owner_of[(y, g["home"])], "b": owner_of[(y, g["away"])],
                              "a_pts": g["home_pts"], "b_pts": g["away_pts"]})
        prec = defaultdict(lambda: [0, 0])
        for g in po:
            for me, win in ((g["home"], "HOME"), (g["away"], "AWAY")):
                prec[me][0 if g["winner"] == win else 1] += 1
            games_out.append({"season": int(y), "period": g["period"], "playoff": True,
                              "a": owner_of[(y, g["home"])], "b": owner_of[(y, g["away"])],
                              "a_pts": g["home_pts"], "b_pts": g["away_pts"]})
        size = len(s["teams"])
        ranked = sorted(s["teams"], key=lambda t: (-(rec[t["team_id"]][0] + 0.5 * rec[t["team_id"]][2]), -rec[t["team_id"]][3]))
        for i, t in enumerate(ranked):
            tid, k = t["team_id"], owner_of[(y, t["team_id"])]
            w, l, ti, pf, pa = rec[tid]
            ap = allplay[tid]
            o = O[k]
            o["seasons"] += 1; o["w"] += w; o["l"] += l; o["t"] += ti; o["pf"] += pf; o["pa"] += pa
            o["ap_w"] += ap[0]; o["ap_l"] += ap[1]; o["ap_t"] += ap[2]
            o["po_w"] += prec[tid][0]; o["po_l"] += prec[tid][1]
            o["playoffs"] += tid in po_teams
            o["titles"] += champ == tid and complete
            o["runner_up"] += runner == tid and complete
            fr = t.get("final_rank")
            o["last"] += (fr == size) if fr else (i == size - 1 and complete)
            o["finish_sum"] += fr or 0; o["finish_n"] += 1 if fr else 0
            o["reg_first"] += i == 0
            season_rows.append({"season": int(y), "owner": k, "team": t["name"], "w": w, "l": l, "t": ti,
                                "pf": round(pf, 1), "pa": round(pa, 1), "reg_rank": i + 1, "final_rank": fr,
                                "playoffs": tid in po_teams, "champion": champ == tid and complete,
                                "allplay_pct": round((ap[0] + 0.5 * ap[2]) / max(sum(ap), 1), 3),
                                "complete": complete})
    owners = []
    for k, o in O.items():
        g = o["w"] + o["l"] + o["t"]; apg = o["ap_w"] + o["ap_l"] + o["ap_t"]
        pct = (o["w"] + 0.5 * o["t"]) / g if g else 0
        ap = (o["ap_w"] + 0.5 * o["ap_t"]) / apg if apg else 0
        owners.append({"owner": k, "name": name[k], "seasons": int(o["seasons"]),
                       "w": int(o["w"]), "l": int(o["l"]), "t": int(o["t"]), "pct": round(pct, 3),
                       "pf": round(o["pf"], 1), "pa": round(o["pa"], 1), "pf_per_game": round(o["pf"] / g, 2) if g else 0,
                       "pa_per_game": round(o["pa"] / g, 2) if g else 0,
                       "allplay_pct": round(ap, 3), "luck_wins": round((pct - ap) * g, 1),
                       "playoffs": int(o["playoffs"]), "po_w": int(o["po_w"]), "po_l": int(o["po_l"]),
                       "titles": int(o["titles"]), "runner_up": int(o["runner_up"]), "last": int(o["last"]),
                       "reg_first": int(o["reg_first"]),
                       "avg_finish": round(o["finish_sum"] / o["finish_n"], 2) if o["finish_n"] else None})
    owners.sort(key=lambda r: (-r["titles"], -r["pct"]))
    for g in games_out:                        # winner first
        if (g["b_pts"] or 0) > (g["a_pts"] or 0):
            g["a"], g["b"], g["a_pts"], g["b_pts"] = g["b"], g["a"], g["b_pts"], g["a_pts"]
        g["margin"] = round(abs((g["a_pts"] or 0) - (g["b_pts"] or 0)), 2)
    records = {
        "high_week": sorted(weekly, key=lambda r: -r["pts"])[:10],
        "low_week": sorted(weekly, key=lambda r: r["pts"])[:10],
        "blowouts": sorted(games_out, key=lambda g: -g["margin"])[:10],
        "closest": sorted(games_out, key=lambda g: g["margin"])[:10],
        "best_seasons_pf": sorted(season_rows, key=lambda r: -r["pf"] / max(r["w"] + r["l"] + r["t"], 1))[:10],
    }
    latest = max(seasons)
    me_team = None
    try:
        cfgp = os.path.join(ROOT, "gm", "leagues", f"kuhn_{latest}.json")
        me_team = json.load(open(cfgp)).get("my_team_id") if os.path.exists(cfgp) else None
    except Exception:
        pass
    me = owner_of.get((latest, int(me_team))) if me_team is not None else None
    champs = {r["season"]: r["owner"] for r in season_rows if r["champion"]}
    return {"seasons": sorted({int(y) for y in seasons}), "owners": owners, "names": name, "me": me,
            "champions": champs, "games": games_out, "league": (seasons[latest].get("settings") or {}).get("name"),
            "season_rows": season_rows, "h2h": [{"a": a, "b": b, "w": v[0], "l": v[1], "t": v[2]} for (a, b), v in h2h.items()],
            "records": records}


def md(H):
    n = H["names"]; L = []
    yrs = H["seasons"]
    L.append(f"# League history, {yrs[0]}-{yrs[-1]}\n")
    L.append("## All-time standings (regular season)\n")
    L.append("| Owner | Seasons | W-L-T | Win% | All-play% | Luck (wins) | PF/g | PA/g | Playoffs | Playoff W-L | Titles | 2nd | Last |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for o in sorted(H["owners"], key=lambda r: -r["pct"]):
        L.append(f"| {o['name']} | {o['seasons']} | {o['w']}-{o['l']}-{o['t']} | {o['pct']:.3f} | {o['allplay_pct']:.3f} | "
                 f"{o['luck_wins']:+.1f} | {o['pf_per_game']:.1f} | {o['pa_per_game']:.1f} | {o['playoffs']} | {o['po_w']}-{o['po_l']} | "
                 f"{o['titles']} | {o['runner_up']} | {o['last']} |")
    L.append("\n## Season by season\n")
    for y in yrs:
        rows = sorted([r for r in H["season_rows"] if r["season"] == y], key=lambda r: r["reg_rank"])
        ch = next((r for r in rows if r["champion"]), None)
        L.append(f"**{y}**" + (f" -- champion: {n[ch['owner']]} ({ch['team']})" if ch else " -- in progress"))
        L.append("")
        L.append("| Reg | Owner | Team | W-L-T | PF | PA | All-play% | Final |")
        L.append("|---|---|---|---|---|---|---|---|")
        for r in rows:
            L.append(f"| {r['reg_rank']} | {n[r['owner']]} | {r['team']} | {r['w']}-{r['l']}-{r['t']} | {r['pf']:.1f} | {r['pa']:.1f} | "
                     f"{r['allplay_pct']:.3f} | {r['final_rank'] or ('🏆' if r['champion'] else '')} |")
        L.append("")
    R = H["records"]
    L.append("## Records\n")
    L.append("Highest weekly scores: " + "; ".join(f"{r['pts']:.1f} {n[r['owner']]} ({r['season']} wk {r['period']})" for r in R["high_week"][:5]))
    L.append("\nLowest weekly scores: " + "; ".join(f"{r['pts']:.1f} {n[r['owner']]} ({r['season']} wk {r['period']})" for r in R["low_week"][:5]))
    L.append("\nBiggest blowouts: " + "; ".join(f"{n[g['a']]} {g['a_pts']:.1f} - {g['b_pts']:.1f} {n[g['b']]} ({g['season']} wk {g['period']})" for g in R["blowouts"][:5]))
    L.append("\nClosest games: " + "; ".join(f"{n[g['a']]} {g['a_pts']:.2f} - {g['b_pts']:.2f} {n[g['b']]} ({g['season']} wk {g['period']})" for g in R["closest"][:5]))
    return "\n".join(L) + "\n"


def main():
    H = build(load())
    json.dump(H, open(OUT_JSON, "w"), indent=1)
    open(OUT_MD, "w").write(md(H))
    from datetime import datetime, timezone
    with open(OUT_JS, "w", encoding="utf-8") as fh:        # the League History page (docs/history.html)
        fh.write("// baked by scripts/league_history.py -- do not edit\nwindow.HISTORY_DATA=")
        json.dump({**H, "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")}, fh, separators=(",", ":"))
        fh.write(";\n")
    print(f"seasons {H['seasons']}, {len(H['owners'])} owners -> {os.path.relpath(OUT_MD, ROOT)}")
    for o in sorted(H["owners"], key=lambda r: -r["pct"]):
        print(f"  {o['name'][:22]:22s} {o['seasons']}y {o['w']}-{o['l']}-{o['t']} {o['pct']:.3f} allplay {o['allplay_pct']:.3f} "
              f"luck {o['luck_wins']:+.1f} PF/g {o['pf_per_game']:.1f} playoffs {o['playoffs']} ({o['po_w']}-{o['po_l']}) titles {o['titles']}")


if __name__ == "__main__":
    main()
