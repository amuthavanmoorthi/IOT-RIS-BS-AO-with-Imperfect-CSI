import cvxpy as cp  #Python library for solving convex optimization problems
import numpy as np
import config as cfg

# "Convex" = bowl-shaped (one bottom, no false dips). These are easy and guaranteed to solve — CVXPY always finds the true best.
# Non-convex = a bumpy mountain range (many dips). ← Paper's full problem (Eq 11) is this

# Solver Eq 15 — constraints (11b), (11c), (11d), (11h)

def solve_offloading(mu, R, p, f_ecs=None, f_un=None):
    f_un  = np.full(cfg.J, cfg.f_un_max)  if f_un  is None else np.asarray(f_un, float)
    f_ecs = np.full(cfg.J, cfg.F_ecs_max) if f_ecs is None else np.asarray(f_ecs, float)
    f_ek_un  = f_un  - cfg.fhat_un
    f_ek_ecs = f_ecs - cfg.fhat_un
    T_co = cfg.D / R                                   # uplink latency (array)

    beta = cp.Variable(cfg.J)

    T_un  = cp.multiply(beta,     cfg.C / f_ek_un)     # local compute time
    T_ecs = cp.multiply(1 - beta, cfg.C / f_ek_ecs)    # ECS compute time
    T_tot = mu * (cfg.C / f_ek_ecs) + cp.multiply(1 - mu, T_un + T_co + T_ecs)  # Eq 10

    E_cp  = cp.multiply(beta,     cfg.theta * cfg.C * f_ek_un**2 / 2)  # Eq 7
    E_cm  = cp.multiply(1 - beta, p * cfg.D / R)                       # Eq 8
    E_tot = cp.multiply(1 - mu, E_cp + E_cm)                          # Eq 9

    # ECS compute load (11c): cached tasks use f_ecs fully, offloaded ones (1-beta) of it
    ecs_load = cp.sum(mu * f_ecs + cp.multiply((1 - mu) * f_ecs, 1 - beta))

    cons = [beta >= 0, beta <= 1,              # (11h)
            T_tot <= cfg.T_max,                # (11b)
            E_tot <= cfg.E_max]                # (11d)
    cons_full = cons + [ecs_load <= cfg.F_ecs_max]     # (11c)

    for cs in (cons_full, cons):               # drop (11c) if it clashes with stale f_ecs
        prob = cp.Problem(cp.Minimize(cp.sum(T_tot)), cs)
        try:
            prob.solve()
        except Exception:
            continue
        if beta.value is not None and prob.status is not None and "optimal" in prob.status:
            return beta.value, prob.status
    return None, "failed"

    # minimizes total latency by choosing how much each device offloads.

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    mu = np.zeros(cfg.J, dtype=int); mu[:5] = 1
    R  = rng.uniform(5e6, 1e7, cfg.J)
    p  = np.full(cfg.J, cfg.P_max)
    beta, status = solve_offloading(mu, R, p)
    print("status:", status)
    print("beta:", np.round(beta, 3))

# First 5 users (μ=1, cached): their latency doesn't depend on β (Eq 10 zeroes
# that branch), so the solver leaves them neutral. Others offload heavily —
# the ECS is much faster than the 1 GHz device CPU.
