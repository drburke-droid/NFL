"""Trade fairness scorer: only starters score, the wire is the floor, and only three keepers count."""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gm import fairness as fx


class Cfg:
    starters = [("QB", 1), ("RB", 2), ("WR", 2), ("TE", 1), ("FLEX", 1)]
    raw = {"roster": {"flex_eligibility": {"FLEX": ["RB", "WR", "TE"]}}}


def P(key, pos, mean, p=1.0, bye=None):
    return {"key": key, "name": key, "pos": pos, "mean": mean, "p_play": p, "bye": bye}


WIRE = {pos: P("w" + pos, pos, m) for pos, m in (("QB", 20.0), ("RB", 8.0), ("WR", 9.0), ("TE", 8.0))}
BASE = [P("qb", "QB", 22), P("rb1", "RB", 15), P("rb2", "RB", 12), P("wr1", "WR", 16), P("wr2", "WR", 13),
        P("wr3", "WR", 11), P("te", "TE", 10)]


def pts(players, weeks=(13, 14)):
    return float(np.mean(fx.lineup_points(Cfg, players, list(weeks), WIRE, n=500)))


def test_a_player_below_the_wire_adds_nothing():
    assert abs(pts(BASE + [P("scrub", "RB", 6)]) - pts(BASE)) < 1e-9


def test_a_bench_player_earns_only_the_weeks_he_plays():
    # a 10.5 back behind the flex (wr3 at 11) is worth something only when a starter is on bye
    cover = P("rb3", "RB", 10.5)
    assert abs(pts(BASE + [cover]) - pts(BASE)) < 1e-9
    bye = [dict(v, bye=13) if v["key"] == "rb1" else v for v in BASE]
    assert abs(pts(bye + [cover]) - pts(bye) - (10.5 - 8.0)) < 1e-9          # week 13: he starts over the wire


def test_injury_risk_is_drawn_so_depth_is_worth_something():
    fragile = [dict(v, p_play=0.5) if v["key"] == "rb1" else v for v in BASE]
    assert pts(fragile + [P("rb3", "RB", 10.5)]) > pts(fragile) + 0.5


def test_only_three_keepers_count():
    kv = {"a": 30, "b": 20, "c": 10, "d": 9}
    assert fx.top_keepers(["a", "b", "c", "d"], kv) == 60
    assert fx.top_keepers(["a", "b", "c"], kv) == fx.top_keepers(["a", "b", "c", "d"], kv)


def test_verdict_bands_are_per_week():
    assert fx.verdict(5, 5) == "even" and fx.verdict(-15, 5) == "leans one way"
    assert fx.verdict(30, 5) == "lopsided" and fx.verdict(60, 5) == "very lopsided"


def test_keeper_value_follows_the_new_owners_inflation():
    players = [{"n": "x", "kval": 10.0, "k_miss": 12.0, "k_play": 10.0}]
    teams = [{"id": "1", "bump": 3.0}, {"id": "2", "bump": 5.0}, {"id": "3", "bump": 4.0}]
    f = fx.keeper_by_owner(players, teams)
    assert f("x", "1") == 12.0 and f("x", "2") == 10.0 and abs(f("x", "3") - 11.0) < 1e-9
    assert fx.top_keepers(["x"], f, team="1") > fx.top_keepers(["x"], f, team="2")
