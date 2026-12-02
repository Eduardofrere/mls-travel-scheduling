"""Exact pattern-based model (used for MLS5 and MLS6).

Idea (generalising Birge, 2004): enumerate, for every team, all individual
season patterns (bye / home / away-at-city for each day) that respect the
'at most U consecutive away games' rule. If a schedule with total travel UB is
known, any better schedule must give each team t travel <= LB_t + (UB - sum LB),
because every other team s travels at least LB_s. Only those patterns are kept.
A small MIP then picks one pattern per team so that every visit is matched by a
home game of the host team on the same day. Its optimum is the global optimum.
Usage: python exact_patterns.py MLS5 24015
"""
import itertools
import json
import sys
import time

import pulp

from data import instance
from model import team_lower_bound

name = sys.argv[1]
UB = int(sys.argv[2])
U = 2
teams, dist = instance(name)
n = len(teams)
D = 2 * n if n % 2 else 2 * (n - 1)
n_home = n_away = n - 1
n_bye = D - n_home - n_away
LB = [team_lower_bound(t, n, dist, U) for t in range(n)]
slack = UB - sum(LB)

t0 = time.time()
patterns = {}
for t in range(n):
    others = [c for c in range(n) if c != t]
    keep = []
    # choose which days are bye / home / away
    for away_days in itertools.combinations(range(D), n_away):
        run, ok = 0, True
        aset = set(away_days)
        for d in range(D):
            run = run + 1 if d in aset else 0
            if run > U:
                ok = False
                break
        if not ok:
            continue
        rest = [d for d in range(D) if d not in aset]
        for bye_days in itertools.combinations(rest, n_bye):
            for order in itertools.permutations(others):
                seq, k = [], 0
                for d in range(D):
                    if d in aset:
                        seq.append(order[k]); k += 1
                    elif d in bye_days:
                        seq.append("B")
                    else:
                        seq.append("H")
                prev, cost = t, 0
                for s in seq:
                    c = s if isinstance(s, int) else t
                    cost += dist[prev][c]
                    prev = c
                cost += dist[prev][t]
                if cost <= LB[t] + slack:
                    keep.append((cost, seq))
    patterns[t] = keep
enum_time = time.time() - t0

prob = pulp.LpProblem("patterns", pulp.LpMinimize)
p = {(t, k): pulp.LpVariable(f"p_{t}_{k}", cat="Binary")
     for t in range(n) for k in range(len(patterns[t]))}
prob += pulp.lpSum(patterns[t][k][0] * v for (t, k), v in p.items())
for t in range(n):
    prob += pulp.lpSum(p[t, k] for k in range(len(patterns[t]))) == 1
for d in range(D):
    if n_bye:
        prob += pulp.lpSum(p[t, k] for (t, k) in p if patterns[t][k][1][d] == "B") == 1
    for j in range(n):
        home = pulp.lpSum(p[j, k] for k in range(len(patterns[j])) if patterns[j][k][1][d] == "H")
        visits = pulp.lpSum(p[t, k] for (t, k) in p if t != j and patterns[t][k][1][d] == j)
        prob += home == visits
t1 = time.time()
prob.solve(pulp.HiGHS(msg=False))
solve_time = time.time() - t1
status = pulp.LpStatus[prob.status]
obj = pulp.value(prob.objective) if status == "Optimal" else None
chosen = {t: patterns[t][k] for (t, k), v in p.items() if v.varValue and v.varValue > 0.5}
res = {"instance": name, "UB_used": UB, "LB": LB, "slack": slack,
       "patterns_per_team": [len(patterns[t]) for t in range(n)],
       "enum_time": enum_time, "solve_time": solve_time, "status": status,
       "optimum": obj, "per_team": [chosen[t][0] for t in range(n)] if obj else None,
       "schedule": [chosen[t][1] for t in range(n)] if obj else None}
with open(f"results/exact_patterns_{name}.json", "w") as f:
    json.dump(res, f, indent=1)
print({k: v for k, v in res.items() if k != "schedule"})
