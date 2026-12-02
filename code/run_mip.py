"""Run the exact MIP on one instance and save the result.
Usage: python run_mip.py MLS5 1800 4
"""
import json
import os
import sys

from data import instance
from model import solve_mip, team_lower_bound, travel_from_locations

name = sys.argv[1]
time_limit = float(sys.argv[2]) if len(sys.argv) > 2 else 600
threads = int(sys.argv[3]) if len(sys.argv) > 3 else 1
teams, dist = instance(name)
n = len(teams)
res = solve_mip(n, dist, time_limit=time_limit, threads=threads)
res["instance"] = name
res["team_lower_bounds"] = [team_lower_bound(t, n, dist) for t in range(n)]
if res["locations"]:
    res["per_team"] = travel_from_locations(res["locations"], dist)
os.makedirs("results", exist_ok=True)
with open(f"results/mip_{name}.json", "w") as f:
    json.dump(res, f, indent=1)
print({k: v for k, v in res.items() if k != "locations"})
