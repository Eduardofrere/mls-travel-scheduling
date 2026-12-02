"""All heuristic experiments. Results are written to results/experiments.json.
Usage: python experiments.py [n_processes]
"""
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from data import instance, INSTANCES, PAPER_DIST, PAPER_TEAMS, PAPER_SAMPLE_LOCATIONS, \
    PAPER_SAMPLE_TOTAL, CITY_COORDS, haversine_miles
from model import is_valid_drr, n_slots, team_lower_bound, travel_from_locations
from sa import anneal, construct, MOVES

N_SEEDS = 30
ITERS = {"MLS5": 300_000, "MLS6": 300_000, "MLS8": 1_000_000, "MLS10": 1_000_000}
BASE = dict(T0=1000.0, Tf=1.0, L=200, theta=1.02)


def mean_dist(d):
    n = len(d)
    return sum(map(sum, d)) / (n * (n - 1))


def run(job):
    """job = (tag, instance, seed, overrides). Returns a compact record."""
    tag, name, seed, over = job
    teams, d = instance(name)
    n = len(teams)
    p = dict(BASE, iters=ITERS[name], w=0.5 * mean_dist(d))
    p.update(over)
    p["trace_every"] = max(1, p["iters"] // 100)
    r = anneal(n, d, seed=seed, **p)
    return {"tag": tag, "instance": name, "seed": seed, "params": over,
            "best_travel": r["best_travel"], "per_team": r["per_team"],
            "initial_travel": r["initial_travel"], "initial_viol": r["initial_viol"],
            "runtime": r["runtime"], "trace": r["trace"],
            "schedule": r["schedule"]}


def validation():
    out = {}
    loc = [[c - 1 for c in row] for row in PAPER_SAMPLE_LOCATIONS]
    out["sample_total_computed"] = sum(travel_from_locations(loc, PAPER_DIST))
    out["sample_total_paper"] = PAPER_SAMPLE_TOTAL
    out["sample_per_team"] = travel_from_locations(loc, PAPER_DIST)
    diffs = []
    for i in range(5):
        for j in range(i + 1, 5):
            h = haversine_miles(CITY_COORDS[PAPER_TEAMS[i]], CITY_COORDS[PAPER_TEAMS[j]])
            diffs.append(abs(h - PAPER_DIST[i][j]) / PAPER_DIST[i][j])
    out["haversine_max_rel_diff"] = max(diffs)
    rng = random.Random(123)
    ok = True
    for n in (5, 6, 8, 10):
        N, R = n_slots(n)
        S = construct(n, rng)
        ok &= is_valid_drr(S, n)
        for k in range(20_000):
            rng.choice(MOVES)(S, N, R, rng)
            if k % 100 == 0:
                ok &= is_valid_drr(S, n)
    out["moves_preserve_validity"] = bool(ok)
    out["team_lower_bounds"] = {}
    for name in INSTANCES:
        teams, d = instance(name)
        out["team_lower_bounds"][name] = [team_lower_bound(t, len(teams), d) for t in range(len(teams))]
    out["distances"] = {name: instance(name) for name in INSTANCES}
    return out


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    jobs = []
    # E2: main comparison, SA vs pure descent (hill climbing, T0 = 0)
    for name in INSTANCES:
        for s in range(N_SEEDS):
            jobs.append(("SA", name, s, {}))
            jobs.append(("HC", name, s, {"T0": 0.0}))
    # E4: sensitivity on MLS8 (10 seeds, 300k iterations each)
    for T0 in (100.0, 300.0, 1000.0, 3000.0, 10000.0):
        for s in range(10):
            jobs.append(("sens_T0", "MLS8", 100 + s, {"T0": T0, "iters": 300_000}))
    for Tf in (0.1, 1.0, 10.0, 100.0):
        for s in range(10):
            jobs.append(("sens_Tf", "MLS8", 100 + s, {"Tf": Tf, "iters": 300_000}))
    for th in (1.0, 1.01, 1.02, 1.05, 1.1):
        for s in range(10):
            jobs.append(("sens_theta", "MLS8", 100 + s, {"theta": th, "iters": 300_000}))
    for it in (30_000, 100_000, 300_000, 1_000_000, 3_000_000):
        for s in range(10):
            jobs.append(("sens_iters", "MLS8", 100 + s, {"iters": it}))
    # E5: fairness trade-off on MLS5
    for lam in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
        for s in range(10):
            jobs.append(("fair", "MLS5", 200 + s, {"lam": lam}))

    t0 = time.time()
    with ProcessPoolExecutor(procs) as ex:
        results = list(ex.map(run, jobs, chunksize=1))
    os.makedirs("results", exist_ok=True)
    with open("results/experiments.json", "w") as f:
        json.dump({"validation": validation(), "base_params": BASE, "iters": ITERS,
                   "runs": results, "wall_time": time.time() - t0}, f)
    print("done in", round(time.time() - t0), "s;", len(results), "runs")


if __name__ == "__main__":
    main()
