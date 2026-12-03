"""Score a trade for FAIRNESS: how much value each side gets, on one scale, net of the waiver wire.

The simulator (simulate.evaluate_trade) answers "does this trade raise my title odds?", which is the
right question for the two managers and the wrong one for a league deciding a veto. A 13% team's
title odds barely move whatever it does, so by that measure any trade looks harmless to it. A
fairness review needs the value that changed hands, measured the way the league actually plays:

NOW -- rest-of-season starting-lineup points, over working the wire.
    Each team's expected points from its best legal lineup, every remaining week, before and after.
    * Only starters score, so a bench player is worth only the weeks he fills in (byes, injuries).
    * Injuries are drawn, not averaged: each player plays a week with his own probability, so a
      backup earns his value in the weeks a starter misses. The same draws are used before and
      after, so the difference is the trade and not noise.
    * The waiver player at every position (the average of the five best free agents) is always
      available to both lineups. A player who merely matches the wire adds nothing, and the
      roster spot a 2-for-3 frees up is worth exactly what the wire offers.
    * A team receiving more players than it sends must cut somebody to stay at the roster limit
      (simulate.forced_cuts). That cut is charged to the trade.

FUTURE -- keeper surplus at league prices.
    The change in the team's best-three keeper value (League Values tab: the sum over every keeper
    year left of what the league would pay above the keeper cost). Only the top three count,
    because only three can be kept, so a fourth keeper is worth nothing. Dollars are put on the
    points scale with what the league pays per point over the wire: about $0.23 per season point,
    measured on the 2026 board, the same at every position. So $1 of keeper surplus is about 4.3
    points over waiver.

Then:
    VALUE   = NOW + FUTURE, in points over waiver, for each team.
    GAP     = how far apart the two sides' values are. 0 is a perfectly even trade.
    RATIONALE -- a team in contention (>= 25% to make the playoffs) should gain NOW; a team out of
    it may fairly trade NOW for FUTURE. A team that loses on BOTH counts has no reason to make the
    trade, which is the classic veto signal. That is reported separately from the gap, because a
    lopsided-but-explicable trade (a rebuilder dumping rentals for a keeper) is not collusion.

Per player it also reports value to the team receiving him (his marginal lineup points there:
starter or bench), value to the team giving him up, and his raw points over waiver. The difference
is roster fit: a player is worth more to the team that has to start him.
"""
import functools
import zlib

import numpy as np

from . import simulate as sim

DOLLARS_PER_POINT = 0.233      # league price of a season point over waiver, 2026 board
CONTENDER = 0.25               # playoff odds at or above which a team is playing for now
SKILL = ("QB", "RB", "WR", "TE")


@functools.lru_cache(maxsize=4096)
def _avail(key, n, n_weeks):
    """Deterministic uniform draws per player, so before/after share every injury."""
    return np.random.default_rng(zlib.crc32(str(key).encode())).random((n, n_weeks))


def lineup_points(cfg, players, weeks, waiver, n=2000):
    """Mean expected starting-lineup points per draw, summed over `weeks`.

    players: est records (name, pos, mean, p_play, bye, key). waiver: {pos: est record}.
    Returns an array (n,) of season totals, so callers can difference two rosters draw by draw.
    """
    flex = cfg.raw["roster"].get("flex_eligibility", {})
    dedicated = [(s, c) for s, c in cfg.starters if s not in flex]
    flexes = [(c, flex[s]) for s, c in cfg.starters if s in flex]
    total = np.zeros(n)
    by_pos = {}
    for v in players:
        by_pos.setdefault(v["pos"], []).append(v)
    for wi, w in enumerate(weeks):
        cols = {}
        for pos, vs in by_pos.items():
            m = np.zeros((n, len(vs)))
            for j, v in enumerate(vs):
                plays = (_avail(str(v.get("key", v["name"])), n, len(weeks))[:, wi] < v["p_play"]) & (v.get("bye") != w)
                m[:, j] = np.where(plays, v["mean"], 0.0)
            cols[pos] = m
        for pos, wv in waiver.items():               # the wire is always there, at its expected level
            c = np.full((n, 1), wv["mean"] * wv["p_play"])
            cols[pos] = np.hstack([cols[pos], c]) if pos in cols else c
        left = {}
        for pos, count in dedicated:
            m = -np.sort(-cols.get(pos, np.zeros((n, 0))), axis=1)
            total += m[:, :count].sum(axis=1)
            left[pos] = m[:, count:]
        for count, elig in flexes:
            pool = np.hstack([left.get(p, np.zeros((n, 0))) for p in elig])
            if pool.shape[1]:
                pool = -np.sort(-pool, axis=1)
                total += pool[:, :count].sum(axis=1)
    return total


def _roster(est, team):
    return [dict(v, key=f"{p}") for (t, p), v in est.items() if t == team]


def top_keepers(names, kval, k=3, team=None):
    """Best-k keeper value. kval: {name: $} or a function (name, team) -> $, because a keeper's cost
    depends on where his OWNER finishes (+$5 after a playoff season, +$3 after a miss)."""
    get = kval if callable(kval) else (lambda n, t: kval.get(n, 0.0))
    vals = sorted((get(n, team) for n in names), reverse=True)
    return float(sum(v for v in vals[:k] if v > 0))


def keeper_by_owner(players, teams):
    """kval(name, team) from the League Values board: each player's value at the missed-playoffs and
    playoff bumps, interpolated to the team's expected bump (its playoff odds)."""
    pv = {p["n"]: p for p in players}
    bump = {str(t["id"]): t.get("bump") for t in teams}

    def f(name, team):
        p = pv.get(name)
        if p is None:
            return 0.0
        if "k_miss" not in p or team is None or bump.get(str(team)) is None:
            return float(p.get("kval") or 0.0)
        b_miss, b_play = 3.0, 5.0
        w = min(max((bump[str(team)] - b_miss) / (b_play - b_miss), 0.0), 1.0)
        return float(p["k_miss"] + w * (p["k_play"] - p["k_miss"]))
    return f


def score_trade(cfg, est, moves, kval=None, p_playoffs=None, n=2000, max_keepers=3,
                dollars_per_point=DOLLARS_PER_POINT):
    """moves: [(player_id, from_team, to_team)]. kval: {player name: keeper value $}.
    p_playoffs: {team_id: probability}. Returns a dict per team plus the verdict."""
    est = {(str(t), str(p)): v for (t, p), v in est.items()}
    weeks = sim.week_columns(cfg)
    cap, starters = sim.roster_capacity(cfg), sim.dedicated_starters(cfg)
    waiver = {pos: v for (t, pos), v in est.items() if t == "FA"}
    kval = kval or {}
    _kv = kval if callable(kval) else (lambda n, t: kval.get(n, 0.0))
    # a manager cutting to make room keeps his keepers: hold = keeper value in points a week left
    dest = {str(p): str(b) for p, _, b in moves}
    est = {k: dict(v, hold=max(_kv(v["name"], dest.get(k[1], k[0])), 0.0) / dollars_per_point / max(len(weeks), 1))
           for k, v in est.items()}
    after = sim.apply_trade(est, [(str(p), str(a), str(b)) for p, a, b in moves], cap, starters)
    teams = sorted({str(m[1]) for m in moves} | {str(m[2]) for m in moves})
    out = {"weeks": list(weeks), "teams": {}, "players": []}

    def pts(players):
        return lineup_points(cfg, players, weeks, waiver, n)

    for t in teams:
        before, aft = _roster(est, t), _roster(after, t)
        incoming = [dict(est[(str(a), str(p))], key=str(p)) for p, a, b in moves if str(b) == t]
        sent = {str(p) for p, a, _ in moves if str(a) == t}
        kept = {x["key"] for x in aft}
        cut = [v for v in before + incoming if v["key"] not in kept and v["key"] not in sent]
        now = float(np.mean(pts(aft) - pts(before)))
        kb = top_keepers([v["name"] for v in before], kval, max_keepers, t)
        ka = top_keepers([v["name"] for v in aft], kval, max_keepers, t)
        fut_d = ka - kb
        fut = fut_d / dollars_per_point
        pp = (p_playoffs or {}).get(t)
        role = None if pp is None else ("contender" if pp >= CONTENDER else "rebuilder")
        out["teams"][t] = {"now": now, "now_per_week": now / max(len(weeks), 1),
                           "future_dollars": fut_d, "future": fut, "value": now + fut,
                           "keepers_before": kb, "keepers_after": ka,
                           "cut": [v["name"] for v in cut], "role": role, "p_playoffs": pp}

    # per player: what he is worth to each side's lineup, and on paper
    for p, a, b in moves:
        a, b, p = str(a), str(b), str(p)
        v = dict(est[(a, p)], key=p)
        wv = waiver.get(v["pos"])
        raw = (v["mean"] * v["p_play"] - (wv["mean"] * wv["p_play"] if wv else 0.0)) * len(weeks)
        give_side = _roster(est, a)
        to_old = float(np.mean(pts(give_side) - pts([x for x in give_side if x["key"] != p])))
        recv = _roster(after, b)
        to_new = float(np.mean(pts(recv) - pts([x for x in recv if x["key"] != p]))) if any(
            x["key"] == p for x in recv) else 0.0
        out["players"].append({"name": v["name"], "pos": v["pos"], "from": a, "to": b,
                               "over_waiver": raw, "to_old_team": to_old, "to_new_team": to_new,
                               "keeper_value": _kv(v["name"], a), "keeper_value_new": _kv(v["name"], b)})

    if len(teams) == 2:
        x, y = (out["teams"][t] for t in teams)
        gap = x["value"] - y["value"]
        moved = sum(abs(q["over_waiver"]) for q in out["players"]) + sum(
            abs(q["keeper_value_new"]) / dollars_per_point for q in out["players"])
        out["gap"] = gap
        out["winner"] = teams[0] if gap > 0 else teams[1]
        out["gap_share"] = abs(gap) / moved if moved else 0.0
    flags = []
    for t, r in out["teams"].items():
        if r["now"] < -1 and r["future"] < -1:
            flags.append((t, "loses now AND later: no reason to make this trade"))
        elif r["role"] == "contender" and r["now"] < -1:
            flags.append((t, "a contender getting worse this season"))
        elif r["role"] == "rebuilder" and r["future"] <= 1 and r["value"] < -1:
            flags.append((t, "out of contention but gains no keeper value"))
    out["flags"] = flags
    return out


def verdict(gap_points, weeks):
    """Plain-English band for the gap, in starting-lineup points a week over the rest of the year."""
    per_wk = abs(gap_points) / max(weeks, 1)
    if per_wk < 2:
        return "even"
    if per_wk < 5:
        return "leans one way"
    if per_wk < 10:
        return "lopsided"
    return "very lopsided"
