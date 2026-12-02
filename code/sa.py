"""Simulated Annealing for the travel-minimising double round-robin.

Construction : circle (polygon) method, random team labels and home/away,
               mirrored second half.
Moves        : SwapHomes, SwapRounds, SwapTeams, PartialSwapRounds, PartialSwapTeams
               (all keep a valid double round-robin, see Anagnostopoulos et al. 2006).
Objective    : travel + w * (# broken 'max U consecutive away' rules)
               + lam * (max team travel - min team travel)   [fairness, optional]
"""
import math
import random
import time

from model import n_slots


# ---------------------------------------------------------------- construction
def construct(n, rng):
    N, R = n_slots(n)
    half = N - 1
    S = [[0] * R for _ in range(N)]
    perm = list(range(N))
    rng.shuffle(perm)
    for r in range(half):  # circle method: fix team 0, rotate the others
        ring = [0] + [1 + (k + r) % (N - 1) for k in range(N - 1)]
        for k in range(N // 2):
            a, b = perm[ring[k]], perm[ring[N - 1 - k]]
            if rng.random() < 0.5:
                a, b = b, a
            S[a][r], S[b][r] = b + 1, -(a + 1)
            S[a][r + half], S[b][r + half] = -(b + 1), a + 1  # mirrored return game
    return S


# ---------------------------------------------------------------- evaluation
def evaluate(S, n, dist, U, w, lam):
    per_team = []
    viol = 0
    for t in range(n):
        prev, tot, run = t, 0, 0
        for v in S[t]:
            k = abs(v) - 1
            if v > 0 or k >= n:  # home game or bye: team is at home
                c, run = t, 0
            else:
                c, run = k, run + 1
                if run > U:
                    viol += 1
            tot += dist[prev][c]
            prev = c
        tot += dist[prev][t]
        per_team.append(tot)
    travel = sum(per_team)
    cost = travel + w * viol
    if lam:
        cost += lam * (max(per_team) - min(per_team))
    return cost, travel, viol, per_team


# ---------------------------------------------------------------- moves
def swap_homes(S, N, R, rng):
    i, j = rng.sample(range(N), 2)
    for r in range(R):
        if abs(S[i][r]) == j + 1:
            S[i][r], S[j][r] = -S[i][r], -S[j][r]


def swap_rounds(S, N, R, rng):
    a, b = rng.sample(range(R), 2)
    for row in S:
        row[a], row[b] = row[b], row[a]


def swap_teams(S, N, R, rng):
    i, j = rng.sample(range(N), 2)
    for r in range(R):
        if abs(S[i][r]) == j + 1:
            continue
        S[i][r], S[j][r] = S[j][r], S[i][r]
        oi, oj = abs(S[i][r]) - 1, abs(S[j][r]) - 1
        S[oi][r] = (1 if S[oi][r] > 0 else -1) * (i + 1)
        S[oj][r] = (1 if S[oj][r] > 0 else -1) * (j + 1)


def partial_swap_rounds(S, N, R, rng):
    t = rng.randrange(N)
    a, b = rng.sample(range(R), 2)
    group, stack = {t}, [t]
    while stack:  # smallest set of teams closed under opponents in rounds a, b
        u = stack.pop()
        for r in (a, b):
            o = abs(S[u][r]) - 1
            if o not in group:
                group.add(o)
                stack.append(o)
    for u in group:
        S[u][a], S[u][b] = S[u][b], S[u][a]


def partial_swap_teams(S, N, R, rng):
    i, j = rng.sample(range(N), 2)
    r0 = rng.randrange(R)
    if abs(S[i][r0]) == j + 1:
        return
    pos_i = {S[i][r]: r for r in range(R)}  # signed opponent -> round for team i
    rounds, r = [r0], r0
    while True:  # ejection chain: i takes j's game, then must give up its own copy
        r = pos_i[S[j][r]]
        if r == r0:
            break
        rounds.append(r)
    for r in rounds:
        S[i][r], S[j][r] = S[j][r], S[i][r]
        oi, oj = abs(S[i][r]) - 1, abs(S[j][r]) - 1
        S[oi][r] = (1 if S[oi][r] > 0 else -1) * (i + 1)
        S[oj][r] = (1 if S[oj][r] > 0 else -1) * (j + 1)


MOVES = [swap_homes, swap_rounds, swap_teams, partial_swap_rounds, partial_swap_teams]


# ---------------------------------------------------------------- annealing
def anneal(n, dist, seed=0, U=2, iters=200_000, T0=1000.0, Tf=1.0, alpha=None, L=200,
           w=1000.0, theta=1.0, lam=0.0, trace_every=1000, S0=None):
    """Run SA. T0 = 0 gives a pure descent (hill-climbing) baseline.
    Geometric cooling T <- alpha*T every L iterations; if alpha is None it is
    chosen so that T falls from T0 to Tf exactly over the iteration budget.
    theta > 1 enables the adaptive penalty: every L iterations the weight w is
    multiplied by theta if the current schedule breaks rules, divided otherwise.
    Returns the best feasible schedule found and a convergence trace."""
    rng = random.Random(seed)
    if alpha is None:
        alpha = (Tf / T0) ** (L / iters) if T0 > 0 else 1.0
    w_min = w
    N, R = n_slots(n)
    S = S0 if S0 is not None else construct(n, rng)
    cost, travel, viol, per_team = evaluate(S, n, dist, U, w, lam)
    init = (travel, viol)
    best = None  # (cost, travel, per_team, schedule) among feasible solutions
    if viol == 0:
        best = (cost, travel, per_team, [row[:] for row in S])
    T = T0
    trace = []
    t_start = time.perf_counter()
    for it in range(1, iters + 1):
        cand = [row[:] for row in S]
        rng.choice(MOVES)(cand, N, R, rng)
        c2, tr2, v2, pt2 = evaluate(cand, n, dist, U, w, lam)
        delta = c2 - cost
        if delta <= 0 or (T > 0 and rng.random() < math.exp(-delta / T)):
            S, cost, travel, viol, per_team = cand, c2, tr2, v2, pt2
            if viol == 0 and (best is None or cost < best[0]):
                best = (cost, travel, per_team, [row[:] for row in S])
        if it % L == 0:
            T *= alpha
            if theta > 1:  # strategic oscillation of the penalty weight
                w = w * theta if viol > 0 else max(w_min, w / theta)
                cost = travel + w * viol + (lam * (max(per_team) - min(per_team)) if lam else 0)
                # (the stored best is feasible, so its cost does not depend on w)
        if it % trace_every == 0:
            trace.append((it, time.perf_counter() - t_start,
                          best[1] if best else None))
    runtime = time.perf_counter() - t_start
    return {"best_cost": best[0] if best else None,
            "best_travel": best[1] if best else None,
            "per_team": best[2] if best else None,
            "schedule": best[3] if best else None,
            "initial_travel": init[0], "initial_viol": init[1],
            "runtime": runtime, "trace": trace}
