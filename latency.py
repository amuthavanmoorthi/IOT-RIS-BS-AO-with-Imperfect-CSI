import config as cfg

#  Processing latency (Eq 6) — local or ECS
def proc_latency(zeta, f, fhat):
    f_ek = f - fhat            # real rate = estimate - DT error
    return zeta * cfg.C / f_ek # time = cycles / rate

    # zeta=beta for local, zeta=1-beta for offloaded. f_ek is the DT-corrected true speed.

# Energy (Eq 7–9)
def energy(beta, mu, p, R):
    f_ek_un = cfg.f_un_max - cfg.fhat_un
    E_cp = beta * cfg.theta * cfg.C * f_ek_un**2 / 2   # compute energy (Eq 7)
    E_cm = (1 - beta) * p * cfg.D / R                  # comm energy   (Eq 8)
    return (1 - mu) * (E_cp + E_cm)                    # total         (Eq 9)

#  compute cost grows with CPU speed²; comm cost = power × airtime. mu=1 (cached) zeroes it.

#  Total latency (Eq 10)
def total_latency(beta, mu, T_co, f_un=None, f_ecs=None):
    f_un  = cfg.f_un_max  if f_un  is None else f_un
    f_ecs = cfg.F_ecs_max if f_ecs is None else f_ecs
    f_ek_un  = f_un  - cfg.fhat_un
    f_ek_ecs = f_ecs - cfg.fhat_un          # reuse fhat for ECS (assumed)
    T_un  = beta       * cfg.C / f_ek_un    # local compute
    T_ecs = (1 - beta) * cfg.C / f_ek_ecs   # ECS compute
    return mu*cfg.C/f_ek_ecs + (1 - mu)*(T_un + T_co + T_ecs)

    #  mu=1 - task cached at ECS (just ECS time). mu=0 - local + uplink + ECS.

if __name__ == "__main__":
    R = 1e7                       # 10 Mbit/s dummy rate
    T_co = cfg.D / R
    T = total_latency(beta=0.5, mu=0, T_co=T_co)
    E = energy(beta=0.5, mu=0, p=cfg.P_max, R=R)
    print(f"T_tot={T*1e3:.3f} ms   E_tot={E*1e3:.3f} mJ")
    #T_tot = 10.572 ms — for this dummy case (half local / half offloaded, not cached, 10 Mbit/s rate), one task takes ~10.6 ms end-to-end.
    #E_tot = 0.204 mJ — energy per task, well under the 3 mJ budget (E_max). Healthy.