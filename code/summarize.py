"""Summarise the saved results into numbers and LaTeX/pgfplots snippets.
Usage: python summarize.py   (reads results/*.json, writes results/summary.json and results/tex/*.tex)
"""
import json
import os
import statistics as st

from data import INSTANCES, instance
from model import team_lower_bound

R = json.load(open("results/experiments.json"))
runs = R["runs"]
os.makedirs("results/tex", exist_ok=True)


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


summary = {"validation": {k: v for k, v in R["validation"].items() if k != "distances"}}

# ---------------------------------------------------------------- bounds
best_known, bound = {}, {}
for name in INSTANCES:
    teams, d = instance(name)
    n = len(teams)
    lb = sum(team_lower_bound(t, n, d) for t in range(n))
    mip = load(f"results/mip_{name}.json")
    pat = load(f"results/exact_patterns_{name}.json")
    heur = min(r["best_travel"] for r in runs if r["instance"] == name and r["tag"] in ("SA", "HC")
               and r["best_travel"] is not None)
    bk = heur
    b = lb
    if mip and mip.get("objective") is not None:
        bk = min(bk, round(mip["objective"]))
    if mip and mip.get("bound") is not None:
        b = max(b, mip["bound"])
    if pat and pat.get("optimum") is not None:
        bk = min(bk, round(pat["optimum"]))
        b = max(b, pat["optimum"])  # proven optimum
    best_known[name], bound[name] = bk, b
    summary[name] = {"n": n, "LB_relax": lb, "mip": {k: v for k, v in (mip or {}).items() if k != "locations"},
                     "patterns": {k: v for k, v in (pat or {}).items() if k != "schedule"},
                     "best_known": bk, "best_bound": b}

# ---------------------------------------------------------------- main table
lines = []
box = {}
for name in INSTANCES:
    for tag in ("SA", "HC"):
        rs = [r for r in runs if r["instance"] == name and r["tag"] == tag]
        vals = [r["best_travel"] for r in rs if r["best_travel"] is not None]
        gaps = [100 * (v - bound[name]) / bound[name] for v in vals]
        hit = sum(1 for v in vals if v == best_known[name])
        s = {"runs": len(rs), "feasible": len(vals), "best": min(vals), "mean": st.mean(vals),
             "sd": st.pstdev(vals), "median": st.median(vals), "worst": max(vals),
             "mean_gap": st.mean(gaps), "best_gap": min(gaps), "hits_best_known": hit,
             "mean_time": st.mean(r["runtime"] for r in rs),
             "init_mean": st.mean(r["initial_travel"] for r in rs)}
        summary[name][tag] = s
        q = sorted(gaps)

        def pct(p):
            k = (len(q) - 1) * p
            f = int(k)
            c = min(f + 1, len(q) - 1)
            return q[f] + (q[c] - q[f]) * (k - f)
        box[(name, tag)] = (pct(0), pct(.25), pct(.5), pct(.75), pct(1))

# ---------------------------------------------------------------- sensitivity
sens = {}
for tag, key in (("sens_T0", "T0"), ("sens_Tf", "Tf"), ("sens_theta", "theta"), ("sens_iters", "iters")):
    rows = {}
    for r in runs:
        if r["tag"] == tag:
            rows.setdefault(r["params"][key], []).append(r)
    out = []
    for k in sorted(rows):
        vals = [r["best_travel"] for r in rows[k] if r["best_travel"] is not None]
        gaps = [100 * (v - bound["MLS8"]) / bound["MLS8"] for v in vals]
        if not vals:
            out.append({"value": k, "feasible": f"0/{len(rows[k])}", "mean_gap": None,
                        "time": st.mean(r["runtime"] for r in rows[k])})
            continue
        out.append({"value": k, "feasible": f"{len(vals)}/{len(rows[k])}",
                    "mean_gap": st.mean(gaps), "sd_gap": st.pstdev(gaps),
                    "mean": st.mean(vals), "best": min(vals),
                    "time": st.mean(r["runtime"] for r in rows[k])})
    sens[key] = out
summary["sensitivity_MLS8"] = sens

# ---------------------------------------------------------------- convergence
conv = {}
for name in ("MLS8", "MLS10"):
    for tag in ("SA", "HC"):
        rs = [r for r in runs if r["instance"] == name and r["tag"] == tag]
        pts = []
        for k in range(len(rs[0]["trace"])):
            t = st.mean(r["trace"][k][1] for r in rs)
            vals = [r["trace"][k][2] for r in rs]
            if any(v is None for v in vals):
                continue
            pts.append((t, 100 * (st.mean(vals) - bound[name]) / bound[name]))
        conv[(name, tag)] = pts

# ---------------------------------------------------------------- fairness
fair = {}
for r in runs:
    if r["tag"] == "fair":
        fair.setdefault(r["params"]["lam"], []).append(r)
fair_out = []
for lam in sorted(fair):
    best = min(fair[lam], key=lambda r: r["best_travel"] + lam * (max(r["per_team"]) - min(r["per_team"])))
    fair_out.append({"lam": lam, "travel": best["best_travel"], "range": max(best["per_team"]) - min(best["per_team"]),
                     "per_team": best["per_team"]})
summary["fairness_MLS5"] = fair_out

json.dump(summary, open("results/summary.json", "w"), indent=1)

# ---------------------------------------------------------------- tex snippets
with open("results/tex/boxplot.tex", "w") as f:
    for (name, tag), (lo, q1, me, q3, hi) in box.items():
        f.write(f"% {name} {tag}\n\\addplot+[boxplot prepared={{lower whisker={lo:.3f}, lower quartile={q1:.3f}, "
                f"median={me:.3f}, upper quartile={q3:.3f}, upper whisker={hi:.3f}}}] coordinates {{}};\n")
with open("results/tex/convergence.tex", "w") as f:
    for (name, tag), pts in conv.items():
        step = max(1, len(pts) // 40)
        f.write(f"% {name} {tag}\n\\addplot coordinates {{" +
                " ".join(f"({t:.3f},{g:.3f})" for t, g in pts[::step] + [pts[-1]]) + "};\n")
print(json.dumps({k: v for k, v in summary.items() if k != "validation"}, indent=1)[:6000])
print(json.dumps(summary["validation"], indent=1))
