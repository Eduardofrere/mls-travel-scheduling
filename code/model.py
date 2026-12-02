"""Schedule representation, evaluation and exact MIP model.

Schedule S: list of rows, one per team (plus a dummy 'bye' team when n is odd).
S[t][r] = +(k+1) if team t hosts team k in round r, -(k+1) if t plays at k.
A real team that meets the dummy has a bye and stays at home (Birge, 2004).
Each team starts at home before round 0 and returns home after the last round.
"""
import time
import pulp


def n_slots(n):
    """Number of teams in the schedule (dummy added if n odd) and rounds."""
    N = n if n % 2 == 0 else n + 1
    return N, 2 * (N - 1)


def locations(S, n):
    """Return loc[t][r]: city index where real team t is in round r."""
    loc = []
    for t in range(n):
        row = []
        for v in S[t]:
            k = abs(v) - 1
            row.append(t if (v > 0 or k >= n) else k)
        loc.append(row)
    return loc


def travel_from_locations(loc, dist):
    per_team = []
    for t, row in enumerate(loc):
        prev, tot = t, 0
        for c in row:
            tot += dist[prev][c]
            prev = c
        tot += dist[prev][t]
        per_team.append(tot)
    return per_team


def violations(S, n, U=2, no_repeat=False):
    """Count breaks of the 'at most U consecutive away games' rule
    (and optionally the no-repeat rule)."""
    v = 0
    for t in range(n):
        run = 0
        for x in S[t]:
            away = x < 0 and abs(x) - 1 < n
            run = run + 1 if away else 0
            if run > U:
                v += 1
        if no_repeat:
            for r in range(len(S[t]) - 1):
                if abs(S[t][r]) == abs(S[t][r + 1]) and abs(S[t][r]) - 1 < n:
                    v += 1
    return v


def evaluate(S, n, dist, U=2, no_repeat=False):
    per_team = travel_from_locations(locations(S, n), dist)
    return sum(per_team), per_team, violations(S, n, U, no_repeat)


def is_valid_drr(S, n):
    """Check the double round-robin structure of S."""
    N, R = n_slots(n)
    seen = set()
    for r in range(R):
        for t in range(N):
            v = S[t][r]
            k = abs(v) - 1
            if k == t or not (0 <= k < N):
                return False
            if S[k][r] != (-(t + 1) if v > 0 else (t + 1)):
                return False
            if v > 0:
                if (t, k) in seen:
                    return False
                seen.add((t, k))
    return len(seen) == N * (N - 1)


# --------------------------------------------------------------------------
# Exact MIP
# --------------------------------------------------------------------------
def team_lower_bound(t, n, dist, U=2):
    """Minimum travel of team t alone: visit every other city once, starting
    and ending at home, with at most U away games per road trip. Exact DP over
    subsets (the single-team relaxation used by Birge, 2004)."""
    others = [c for c in range(n) if c != t]
    m = len(others)
    from itertools import permutations
    trip = {}
    for mask in range(1, 1 << m):
        members = [others[k] for k in range(m) if mask >> k & 1]
        if len(members) <= U:
            trip[mask] = min(dist[t][p[0]] + sum(dist[p[k]][p[k + 1]] for k in range(len(p) - 1))
                             + dist[p[-1]][t] for p in permutations(members))
    INF = float("inf")
    f = [INF] * (1 << m)
    f[0] = 0
    for mask in range(1, 1 << m):
        low = mask & -mask  # the trip must contain the lowest remaining city
        sub = mask
        while sub:
            if sub & low and sub in trip:
                f[mask] = min(f[mask], f[mask ^ sub] + trip[sub])
            sub = (sub - 1) & mask
    return f[(1 << m) - 1]


def solve_mip(n, dist, U=2, time_limit=600, threads=1, msg=False,
              fairness_lambda=0.0, lb_cuts=True):
    """Exact MIP for the travel-minimising double round-robin.

    x[i,j,d] = 1 if i hosts j on day d. Days: 2n if n odd (one bye per day),
    2(n-1) if n even. Location of team t on day d is a linear expression of x.
    y[t,a,b,d] >= 1 when t moves from city a (day d) to city b (day d+1).
    """
    T = range(n)
    D = 2 * n if n % 2 else 2 * (n - 1)
    days = range(D)
    prob = pulp.LpProblem("MLS_travel", pulp.LpMinimize)
    x = {(i, j, d): pulp.LpVariable(f"x_{i}_{j}_{d}", cat="Binary")
         for i in T for j in T if i != j for d in days}

    def z(t, c, d):  # 1 if team t is in city c on day d
        if c == t:
            return 1 - pulp.lpSum(x[j, t, d] for j in T if j != t)
        return x[c, t, d]

    # y[t,a,b,d]: flow of team t from city a (day d) to city b (day d+1);
    # a == b means staying. Flow conservation links y to the locations.
    y = {(t, a, b, d): pulp.LpVariable(f"y_{t}_{a}_{b}_{d}", lowBound=0)
         for t in T for a in T for b in T for d in range(D - 1)}

    team_travel = {}
    for t in T:
        start = pulp.lpSum(dist[t][c] * x[c, t, 0] for c in T if c != t)
        end = pulp.lpSum(dist[c][t] * x[c, t, D - 1] for c in T if c != t)
        mid = pulp.lpSum(dist[a][b] * y[t, a, b, d]
                         for a in T for b in T for d in range(D - 1))
        team_travel[t] = start + mid + end

    total = pulp.lpSum(team_travel.values())
    if fairness_lambda > 0:
        mx = pulp.LpVariable("max_travel", lowBound=0)
        mn = pulp.LpVariable("min_travel", lowBound=0)
        for t in T:
            prob += mx >= team_travel[t]
            prob += mn <= team_travel[t]
        prob += total + fairness_lambda * (mx - mn)
    else:
        prob += total

    for i in T:
        for j in T:
            if i != j:
                prob += pulp.lpSum(x[i, j, d] for d in days) == 1  # each game once
    for t in T:
        for d in days:
            games = pulp.lpSum(x[t, j, d] + x[j, t, d] for j in T if j != t)
            if n % 2 == 0:
                prob += games == 1
            else:
                prob += games <= 1
        for d in range(D - U):  # at most U consecutive away games
            prob += pulp.lpSum(x[j, t, e] for e in range(d, d + U + 1)
                               for j in T if j != t) <= U
    for t in T:
        for d in range(D - 1):
            for a in T:  # flow out of city a on day d
                prob += pulp.lpSum(y[t, a, b, d] for b in T) == z(t, a, d)
            for b in T:  # flow into city b on day d+1
                prob += pulp.lpSum(y[t, a, b, d] for a in T) == z(t, b, d + 1)
    if lb_cuts:  # valid inequality from the single-team relaxation
        for t in T:
            prob += team_travel[t] >= team_lower_bound(t, n, dist, U)

    solver = pulp.HiGHS(msg=msg, timeLimit=time_limit, threads=threads)
    t0 = time.time()
    prob.solve(solver)
    runtime = time.time() - t0

    # read solution and bound
    try:
        h = prob.solverModel
        status = h.modelStatusToString(h.getModelStatus())
    except Exception:
        status = pulp.LpStatus[prob.status]
    sched_loc = None
    has_sol = x[0, 1, 0].varValue is not None
    obj = pulp.value(prob.objective) if has_sol else None
    if obj is not None:
        loc = [[t] * D for t in T]
        for (i, j, d), var in x.items():
            if var.varValue is not None and var.varValue > 0.5:
                loc[j][d] = i
        sched_loc = loc
    try:
        bound = prob.solverModel.getInfo().mip_dual_bound
    except Exception:
        bound = None
    return {"status": status, "objective": obj, "bound": bound,
            "runtime": runtime, "locations": sched_loc,
            "n_binary": len(x), "n_cont": len(y)}
