# Greedy caching policy mu_j (Sec III-B) -- identical to the baseline.
# No CSI-dependent logic here: R already reflects the robust rate computed
# upstream (rate.robust_snr -> rate.rate), so this file just consumes it.

import numpy as np
import config as cfg

def solve_caching(beta, R, f_ecs=None, f_un=None):
    """PAPER Eq. (18) -- SP2, caching policy mu.

    min_mu sum_j T_j^tot(mu_j)  s.t. (10b), (10e), (10f).
    mu_j is integer, so the subproblem is non-convex; solved greedily on
    the uncached service time t_j^s = T_j^un + T_j^co + T_j^ecs (the
    bracketed term of Eq. 8), sorted descending, until S^ecs is hit.
    R is already the ROBUST rate, so t_j^s is computed on margined rates.
    """
    f_un  = np.full(cfg.J, cfg.f_un_max)  if f_un  is None else np.asarray(f_un, float)
    f_ecs = np.full(cfg.J, cfg.F_ecs_max) if f_ecs is None else np.asarray(f_ecs, float)
    f_ek_un  = f_un  - cfg.fhat_un
    f_ek_ecs = f_ecs - cfg.fhat_un

    t_s = np.zeros(cfg.J)
    for j in range(cfg.J):
        T_un  = beta[j]       * cfg.C / f_ek_un[j]
        T_co  = cfg.D / R[j]
        T_ecs = (1 - beta[j]) * cfg.C / f_ek_ecs[j]
        t_s[j] = T_un + T_co + T_ecs

    mu = np.zeros(cfg.J, dtype=int)
    used = 0.0
    for j in np.argsort(-t_s):
        if used + cfg.D <= cfg.S_ecs_max:
            mu[j] = 1
            used += cfg.D
    return mu

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    beta = rng.uniform(0, 1, cfg.J)
    R    = rng.uniform(1e6, 1e7, cfg.J)
    mu = solve_caching(beta, R)
    print("mu =", mu, "| cached:", mu.sum(), "| max fit:", int(cfg.S_ecs_max/cfg.D))
