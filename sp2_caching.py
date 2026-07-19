#  the greedy caching policy µ_j (Sec III-B)

#Logic :  The task that would be slowest if not cached gets cached first, until ECS storage fills.
# (Paper text says "until constraint (11f) is violated" but 11f is the
#  bandwidth budget -- it means the caching capacity (11g).)

import numpy as np
import config as cfg

#Greedy caching policy (Sec III-B)

def solve_caching(beta, R, f_ecs=None, f_un=None):
    f_un  = np.full(cfg.J, cfg.f_un_max)  if f_un  is None else np.asarray(f_un, float)
    f_ecs = np.full(cfg.J, cfg.F_ecs_max) if f_ecs is None else np.asarray(f_ecs, float)
    f_ek_un  = f_un  - cfg.fhat_un
    f_ek_ecs = f_ecs - cfg.fhat_un

    # t^s_j = T_un + T_co + T_ecs  (cost if NOT cached)
    t_s = np.zeros(cfg.J)
    for j in range(cfg.J):
        T_un  = beta[j]       * cfg.C / f_ek_un[j]
        T_co  = cfg.D / R[j]
        T_ecs = (1 - beta[j]) * cfg.C / f_ek_ecs[j]
        t_s[j] = T_un + T_co + T_ecs

    mu = np.zeros(cfg.J, dtype=int)
    used = 0.0
    for j in np.argsort(-t_s):                 # sort descending by cost
        if used + cfg.D <= cfg.S_ecs_max:      # capacity check (11g)
            mu[j] = 1
            used += cfg.D
    return mu

# t_s = how slow each task is without caching. Sort biggest-first, cache while storage allows. mu=1 → cached at ECS.

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    beta = rng.uniform(0, 1, cfg.J)
    R    = rng.uniform(1e6, 1e7, cfg.J)
    mu = solve_caching(beta, R)
    print("mu =", mu, "| cached:", mu.sum(), "| max fit:", int(cfg.S_ecs_max/cfg.D))
