"""Score any trade for fairness: value over the waiver wire, now and as keepers, on one scale.

    python scripts/trade_score.py "Sack me sideways: Trey McBride, Justin Jefferson" \\
                                  "Ugh: Patrick Mahomes, Chase Brown, Sam LaPorta"

Each argument is one side: a team (any unambiguous part of its name) and the players it SENDS.
Add --sims to also run the season simulator for each team's title odds (slower).
See gm/fairness.py for what every number means.
"""
import argparse, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gm import config, fairness as fx, players as gp, simulate as sim  # noqa: E402

LEAGUE = os.path.join(ROOT, "gm", "leagues", "kuhn_2026.json")
VALUES = os.path.join(ROOT, "docs", "values_2026.js")


def load_values(path=VALUES):
    if not os.path.exists(path):
        return {}, {}, []
    s = open(path, encoding="utf-8").read()
    d = json.loads(s[s.index("{"):s.rindex("}") + 1])
    pp = {str(t["id"]): t.get("p_playoffs") for t in d["teams"]}
    return fx.keeper_by_owner(d["players"], d["teams"]), pp, d["players"]


def parse_side(arg, teams):
    name, _, players = arg.partition(":")
    hits = [t for t in teams if name.strip().lower() in t["name"].lower()]
    if len(hits) != 1:
        sys.exit(f"team {name!r} matches {[t['name'] for t in hits] or 'nothing'}")
    return str(hits[0]["team_id"]), [p.strip() for p in players.split(",") if p.strip()]


def find_player(est, team, name):
    hits = [p for (t, p), v in est.items() if t == team and name.lower() in v["name"].lower()]
    if len(hits) != 1:
        sys.exit(f"{name!r} on team {team}: {len(hits)} matches")
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sides", nargs=2)
    ap.add_argument("--league", default=LEAGUE)
    ap.add_argument("--sims", type=int, default=0, help="also simulate title odds with this many seasons")
    ap.add_argument("--draws", type=int, default=2000)
    a = ap.parse_args()
    cfg = config.load(a.league)
    est = {(str(t), str(p)): v for (t, p), v in gp.ros_estimates(cfg).items()}
    kval, pp, vplayers = load_values()
    # fill-in games out, as on the League Values page: a backup whose starter is back is valued in his normal role
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from league_values_bake import role_adjusted
    est = role_adjusted(est, vplayers)
    name = {str(t["team_id"]): t["name"] for t in cfg.teams}
    (ta, pa), (tb, pb) = (parse_side(s, cfg.teams) for s in a.sides)
    moves = [(find_player(est, ta, n), ta, tb) for n in pa] + [(find_player(est, tb, n), tb, ta) for n in pb]
    r = fx.score_trade(cfg, est, moves, kval=kval, p_playoffs=pp, n=a.draws)
    W = len(r["weeks"])
    print(f"Weeks {r['weeks'][0]}-{r['weeks'][-1]} ({W} left). Points are starting-lineup points over working the wire;")
    print(f"keeper $ convert at ${fx.DOLLARS_PER_POINT}/point (what this league pays per season point over waiver).\n")
    print("PLAYERS                       pos  raw over wire | to the team giving him | to the team getting him | keeper value (old -> new owner)")
    for q in r["players"]:
        role = "bench" if q["to_new_team"] < 0.25 * max(q["over_waiver"], 1) else "starts"
        print(f"  {q['name'][:22]:22s} -> {name[q['to']][:14]:14s} {q['pos']:3s} {q['over_waiver']:+6.1f}"
              f"        | {q['to_old_team']:+6.1f}                 | {q['to_new_team']:+6.1f} ({role})        | ${q['keeper_value']:.0f} -> ${q['keeper_value_new']:.0f}")
    print()
    for t, x in r["teams"].items():
        print(f"{name[t]}  ({'playoff odds ' + format(x['p_playoffs'], '.0%') if x['p_playoffs'] is not None else ''}, {x['role'] or '?'})")
        print(f"   NOW     {x['now']:+6.1f} pts ({x['now_per_week']:+.1f}/wk) over working the wire"
              + (f"   [forced cut: {', '.join(x['cut'])}]" if x["cut"] else ""))
        print(f"   FUTURE  {x['future']:+6.1f} pts  (best-3 keepers ${x['keepers_before']:.0f} -> ${x['keepers_after']:.0f}, {x['future_dollars']:+.0f})")
        print(f"   VALUE   {x['value']:+6.1f} pts")
    if "gap" in r:
        print(f"\nGAP: {name[r['winner']]} comes out {abs(r['gap']):.1f} pts ahead ({abs(r['gap']) / W:.1f}/wk) -> "
              f"{fx.verdict(r['gap'], W).upper()}")
    for t, f in r["flags"]:
        print(f"FLAG  {name[t]}: {f}")
    if a.sims:
        e = sim.evaluate_trade(cfg, est, moves, n_sims=a.sims, seed=5)
        for t in (ta, tb):
            b, aa = e["before"][t], e["after"][t]
            print(f"TITLE {name[t]}: {b['p_title']:.1%} -> {aa['p_title']:.1%}   playoffs {b['p_playoffs']:.1%} -> {aa['p_playoffs']:.1%}")


if __name__ == "__main__":
    main()
