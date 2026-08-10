# Latency / energy model (Eq 6-10) -- identical to the perfect-CSI baseline.
# No CSI-dependent logic lives here: this file only consumes R (rate) and
# processing rates f_un/f_ecs as inputs. The imperfect-CSI handling is
# entirely upstream, in rate.py's robust_snr().

import config as cfg

def proc_latency(zeta, f, fhat):
    """PAPER Eq. (6) -- processing latency at node P.

    T_j^P = zeta_j C / (f_j^P - fhat), with zeta_j = beta_j for P = un
    and zeta_j = 1 - beta_j for P = ecs.
    """
    f_ek = f - fhat
    return zeta * cfg.C / f_ek

def energy(beta, mu, p, R):
    """PAPER Eq. (7) -- UN energy consumption E_j^tot.

    E_j^tot = (1-mu_j)[ beta_j theta C (f_j^un - fhat)^2 / 2
                        + (1-beta_j) p_j D / R_j ].
    NOTE: unused in the pipeline -- the enforced energy constraint lives
    inline in sp3_offloading.py and sp4_commcomp.py, which use a per-user
    f_un variable instead of the f_un_max constant hardcoded here.
    """
    f_ek_un = cfg.f_un_max - cfg.fhat_un
    E_cp = beta * cfg.theta * cfg.C * f_ek_un**2 / 2
    E_cm = (1 - beta) * p * cfg.D / R
    return (1 - mu) * (E_cp + E_cm)

def total_latency(beta, mu, T_co, f_un=None, f_ecs=None):
    """PAPER Eq. (8) -- end-to-end latency T_j^tot.

    T_j^tot = mu_j C/(f_j^ecs - fhat)
              + (1-mu_j)[ beta_j C/(f_j^un - fhat) + D/R_j
                          + (1-beta_j) C/(f_j^ecs - fhat) ].
    Cached tasks (mu_j = 1) pay only the ECS service time.
    """
    f_un  = cfg.f_un_max  if f_un  is None else f_un
    f_ecs = cfg.F_ecs_max if f_ecs is None else f_ecs
    f_ek_un  = f_un  - cfg.fhat_un
    f_ek_ecs = f_ecs - cfg.fhat_un
    T_un  = beta       * cfg.C / f_ek_un
    T_ecs = (1 - beta) * cfg.C / f_ek_ecs
    return mu*cfg.C/f_ek_ecs + (1 - mu)*(T_un + T_co + T_ecs)

if __name__ == "__main__":
    R = 1e7
    T_co = cfg.D / R
    T = total_latency(beta=0.5, mu=0, T_co=T_co)
    E = energy(beta=0.5, mu=0, p=cfg.P_max, R=R)
    print(f"T_tot={T*1e3:.3f} ms   E_tot={E*1e3:.3f} mJ")
