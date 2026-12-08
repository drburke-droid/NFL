"""Projected vs actual, every team-week the league has: how good ESPN's projections are, who beats
them, who sets lineups well, and how often the projected favourite wins.

    python scripts/projection_study.py      (reads outputs/espn_lineups.json, outputs/espn_history.json)

Per team-week:
  proj      ESPN's projection for the lineup the manager started
  actual    what that lineup scored
  best      the best lineup the roster could have fielded, in hindsight (points left on the bench = best - actual)
  espn_pick what the manager would have scored starting ESPN's highest-projected lineup instead
  decisions = actual - espn_pick: the manager's own start/sit calls against simply following ESPN
The lineup shape each week is the one the team actually used (slot counts), so a season with a
different shape is handled. Greedy fill, dedicated slots first then flex, which is exact for one
flex slot.
"""
import json, os
from collections import defaultdict
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH, IR, FLEX = 20, 21, 23
ORDER = [0, 2, 4, 6, 16, 17]                  # QB RB WR TE D/ST K, then FLEX


def best_lineup(players, shape, key):
    """Sum of `actual` for the lineup chosen by maximising `key`, given slot counts `shape`."""
    pool = sorted([p for p in players], key=lambda p: -(key(p) or 0))
    used, total = set(), 0.0
    for slot in ORDER + [FLEX] + sorted(set(shape) - set(ORDER) - {FLEX}):
        for _ in range(shape.get(slot, 0)):
            pick = next((i for i, p in enumerate(pool) if i not in used and slot in p[5]), None)
            if pick is None:
                continue
            used.add(pick); total += pool[pick][4] or 0.0
    return total


def rows():
    L = json.load(open(os.path.join(ROOT, "outputs", "espn_lineups.json")))["seasons"]
    H = json.load(open(os.path.join(ROOT, "outputs", "espn_history.json")))["seasons"]
    out = []
    for y, weeks in L.items():
        games = {}
        for g in H[y]["games"]:
            if g.get("away") is not None and g.get("winner") not in (None, "UNDECIDED"):
                games[(g["period"], g["home"])] = (g["away"], g["tier"]); games[(g["period"], g["away"])] = (g["home"], g["tier"])
        for w, teams in weeks.items():
            for t in teams:
                ps = t["players"]
                st = [p for p in ps if p[2] not in (BENCH, IR)]
                if not st or all(p[3] is None for p in st):
                    continue
                shape = defaultdict(int)
                for p in st:
                    shape[p[2]] += 1
                opp = games.get((int(w), t["team_id"]))
                out.append({"season": int(y), "week": int(w), "team": t["team_id"], "owner": t["owner_id"],
                            "opp": opp[0] if opp else None, "tier": opp[1] if opp else None,
                            "proj": sum(p[3] or 0 for p in st), "actual": sum(p[4] or 0 for p in st),
                            "best": best_lineup(ps, shape, lambda p: p[4]),
                            "espn_pick": best_lineup(ps, shape, lambda p: p[3])})
    return out


def main():
    R = rows()
    names = {}
    H = json.load(open(os.path.join(ROOT, "outputs", "league_history.json")))
    names = H["names"]
    nm = lambda k: names.get(k, str(k))
    reg = [r for r in R if r["tier"] == "NONE"]
    print(f"{len(R)} team-weeks with projections ({len(reg)} regular season), seasons {sorted({r['season'] for r in R})}\n")

    print("1) ESPN's projections, by season (team totals, regular season)")
    for y in sorted({r["season"] for r in reg}):
        x = [r for r in reg if r["season"] == y]
        p, a = np.array([r["proj"] for r in x]), np.array([r["actual"] for r in x])
        print(f"  {y}: n={len(x)}  projected {p.mean():6.1f}  actual {a.mean():6.1f}  bias {a.mean() - p.mean():+5.1f}  "
              f"MAE {np.abs(a - p).mean():5.1f}  r={np.corrcoef(p, a)[0, 1]:.2f}")
    by_wk = defaultdict(list)
    for r in reg:
        by_wk[(r["week"] - 1) // 5].append(r["actual"] - r["proj"])
    print("  bias by part of season: " + ", ".join(f"wks {5 * k + 1}-{5 * k + 5}: {np.mean(v):+.1f}" for k, v in sorted(by_wk.items())))

    print("\n2) Projected favourite wins how often")
    key = {(r["season"], r["week"], r["team"]): r for r in R}
    for y in sorted({r["season"] for r in R}):
        fav = n = 0
        for r in R:
            if r["season"] != y or r["opp"] is None or r["team"] > r["opp"]:
                continue
            o = key.get((y, r["week"], r["opp"]))
            if not o or r["proj"] == o["proj"]:
                continue
            n += 1; fav += (r["proj"] > o["proj"]) == (r["actual"] > o["actual"])
        print(f"  {y}: {fav}/{n} = {fav / max(n, 1):.0%}")

    print("\n3) Owners (regular season): beating projections, lineup setting, start/sit calls vs ESPN")
    owners = sorted({r["owner"] for r in reg}, key=nm)
    tab = []
    for o in owners:
        x = [r for r in reg if r["owner"] == o]
        d = np.array([r["actual"] - r["proj"] for r in x])
        bench = np.array([r["best"] - r["actual"] for r in x])
        dec = np.array([r["actual"] - r["espn_pick"] for r in x])
        eff = np.mean([r["actual"] / r["best"] for r in x if r["best"] > 0])
        t1 = stats.ttest_1samp(d, 0); t2 = stats.ttest_1samp(dec, 0)
        lg = {(r["season"], r["week"]): [] for r in x}
        for r in reg:
            if (r["season"], r["week"]) in lg:
                lg[(r["season"], r["week"])].append(r["proj"])
        rel = np.array([r["proj"] - np.mean(lg[(r["season"], r["week"])]) for r in x])
        tab.append((nm(o), len(x), d.mean(), t1.pvalue, bench.mean(), eff, dec.mean(), t2.pvalue, rel.mean(),
                    stats.ttest_1samp(rel, 0).pvalue))
    print(f"  {'owner':18s}  n   projected vs league (p)  vs proj (p)       left on bench  efficiency   own calls vs ESPN's lineup (p)")
    for t in sorted(tab, key=lambda t: -t[8]):
        print(f"  {t[0]:18s} {t[1]:3d}  {t[8]:+5.1f}/wk ({t[9]:.4f})      {t[2]:+5.1f}/wk ({t[3]:.3f})   {t[4]:5.1f}/wk       {t[5]:.1%}       {t[6]:+5.1f}/wk ({t[7]:.3f})")
    print("  Bonferroni threshold for 12 owners: 0.0042")

    print("\n4) Does any of it persist year to year? (owner-season pairs)")
    per = defaultdict(dict)
    for (o, y) in {(r["owner"], r["season"]) for r in reg}:
        x = [r for r in reg if r["owner"] == o and r["season"] == y]
        per[o][y] = (np.mean([r["actual"] - r["proj"] for r in x]), np.mean([r["best"] - r["actual"] for r in x]),
                     np.mean([r["actual"] - r["espn_pick"] for r in x]))
    for i, label in enumerate(("beating projections", "points left on bench", "own calls vs ESPN")):
        pairs = [(v[y][i], v[y + 1][i]) for v in per.values() for y in v if y + 1 in v]
        a, b = np.array(pairs).T
        r_, p_ = stats.pearsonr(a, b)
        print(f"  {label:22s} r={r_:+.2f} p={p_:.3f} (n={len(pairs)})")
    json.dump({"rows": R}, open(os.path.join(ROOT, "outputs", "projection_study.json"), "w"))


if __name__ == "__main__":
    main()
