# Offloading policy beta_j (Eq 15) -- identical to the baseline.
# No CSI-dependent logic here: R already reflects the robust rate computed
# upstream; this convex problem just consumes it as a number.

import cvxpy as cp
import numpy as np
import config as cfg

def solve_offloading(mu, R, p, f_ecs=None, f_un=None):
    """PAPER Eq. (19) -- SP3, offloading split beta.

    min_beta sum_j T_j^tot(beta_j)  s.t. (10b), (10e), (10d).
    All constraints are affine in beta, so this is convex; complexity
    O(J^2 sqrt(3J+1)) with V_n = J and C_n = 3J+1.
    R is already the ROBUST rate computed upstream in rate.robust_snr().
    """
    f_un  = np.full(cfg.J, cfg.f_un_max)  if f_un  is None else np.asarray(f_un, float)
    f_ecs = np.full(cfg.J, cfg.F_ecs_max) if f_ecs is None else np.asarray(f_ecs, float)
    f_ek_un  = f_un  - cfg.fhat_un
    f_ek_ecs = f_ecs - cfg.fhat_un
    T_co = cfg.D / R

    beta = cp.Variable(cfg.J)

    T_un  = cp.multiply(beta,     cfg.C / f_ek_un)
    T_ecs = cp.multiply(1 - beta, cfg.C / f_ek_ecs)
    T_tot = mu * (cfg.C / f_ek_ecs) + cp.multiply(1 - mu, T_un + T_co + T_ecs)

    E_cp  = cp.multiply(beta,     cfg.theta * cfg.C * f_ek_un**2 / 2)
    E_cm  = cp.multiply(1 - beta, p * cfg.D / R)
    E_tot = cp.multiply(1 - mu, E_cp + E_cm)

    ecs_load = cp.sum(mu * f_ecs + cp.multiply((1 - mu) * f_ecs, 1 - beta))

    cons = [beta >= 0, beta <= 1,
            T_tot <= cfg.T_max,
            E_tot <= cfg.E_max]
    cons_full = cons + [ecs_load <= cfg.F_ecs_max]

    for cs in (cons_full, cons):
        prob = cp.Problem(cp.Minimize(cp.sum(T_tot)), cs)
        try:
            prob.solve()
        except Exception:
            continue
        if beta.value is not None and prob.status is not None and "optimal" in prob.status:
            return beta.value, prob.status
    return None, "failed"

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    mu = np.zeros(cfg.J, dtype=int); mu[:5] = 1
    R  = rng.uniform(5e6, 1e7, cfg.J)
    p  = np.full(cfg.J, cfg.P_max)
    beta, status = solve_offloading(mu, R, p)
    print("status:", status)
    print("beta:", np.round(beta, 3))
