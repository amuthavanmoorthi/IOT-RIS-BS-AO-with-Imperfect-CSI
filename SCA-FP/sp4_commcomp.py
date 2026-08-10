# SP4 -- joint communication & computation optimization under imperfect
# CSI (extends the baseline's Eq 16-21 with the robust worst-case rate).
#
# This is where SCA does double duty. The baseline already linearizes the
# URLLC penalty term sqrt(b) around the current point every AO iteration
# (Eq 16-17) -- that IS Successive Convex Approximation. Under imperfect
# CSI we add one more thing to linearize: the rate SLOPE a_j is now
# evaluated on rate.robust_snr() (worst-case SNR after the reverse-triangle
# margin), not the nominal SNR. Re-deriving a_j from the robust SNR every
# AO iteration is what keeps the subproblem convex while staying faithful
# to the (non-convex) worst-case-over-uncertainty-ball problem.
#
# p stays at P_max (as in the baseline): latency strictly decreases with p
# while the energy budget (11d) is enforced through tau, so the paper's
# p-update reduces to the cap whenever (11d) is slack.
#
# Scaling note: f_un/f_ecs are solved in GHz (below) so their O(0.1-30)
# range doesn't dominate the objective. Rate needs the same treatment --
# tau ~ 1/R is O(1e-7) in raw bit/s, which made CLARABEL numerically fail
# once mixed with the GHz variables in one objective. Working in Mbit/s
# (RATE_SCALE) keeps tau ~ O(0.1-10), same trick as GHZ for frequencies.

import cvxpy as cp
import numpy as np
import config as cfg
import rate

GHZ = 1e9    # solve f in GHz for conditioning
MBIT = 1e6   # solve rate in Mbit/s for conditioning (keeps tau ~ O(1))


def solve_commcomp(W, H_rb_hat, h_r_hat, Psi_r, Psi_t, mu, beta, p, eps, b_cur=None):
    """PAPER Eq. (20) -- SP4, joint communication and computation (SCA).

    Objective (20a): sum_j mu_j C/(f_ecs - fhat)
                     + (1-mu_j)[ beta_j C/(f_un - fhat) + D tau_j
                                 + (1-beta_j) C/(f_ecs - fhat) ]
    (20b): R_j^lb(b_j) >= 1/tau_j  and  R_j^lb(b_j) >= R_min
    (20c): beta_j theta C (f_un - fhat)^2 / 2 + (1-beta_j) p_j D tau_j <= E_max
    (20d): Eq. (10b) on the margined latency, (10d)-(10e), boxes

    SCA step: with V_j ~ 1, R_j ~ a_j b_j - c sqrt(b_j), where the slope
    a_j = (B/ln2) ln(1 + gamma_hat_j) is built from the ROBUST SNR
    (rate.robust_snr, Eq. 2/4 + 14) -- this is the robustness entry point.
    The concave sqrt(b_j) is majorized by its tangent at b_hat_j, giving
    the affine lower bound R_j^lb; tau_j >= 1/R_j^lb makes it convex.
    """
    J = cfg.J
    fhat_g = cfg.fhat_un / GHZ
    if b_cur is None:
        b_cur = np.full(J, 1.0 / J)
    b_hat = np.maximum(np.asarray(b_cur, float), 1.0 / (2 * J))

    # robust rate slope a_j = (B/ln2) ln(1+gamma_robust_j) -- the SCA
    # re-linearization point, now built from the worst-case SNR
    a = np.zeros(J)
    for j in range(J):
        Psi = Psi_r if j < cfg.Jr else Psi_t
        g = rate.robust_snr(W[:, j], H_rb_hat, h_r_hat[:, j], Psi, p[j], b_hat[j], eps[j])
        a[j] = (cfg.B / np.log(2)) * np.log(1 + g)
    a = np.maximum(a, 1.0) / MBIT                       # Mbit/s
    c_pen = (cfg.B / np.log(2)) * rate.Qinv(cfg.eps) / np.sqrt(cfg.eta * cfg.B) / MBIT
    R_min_m = cfg.R_min / MBIT

    b     = cp.Variable(J, nonneg=True)
    tau   = cp.Variable(J, nonneg=True)   # tau_j >= 1/R_j  (R_j in Mbit/s)
    f_un  = cp.Variable(J)                # GHz
    f_ecs = cp.Variable(J)                # GHz

    T_list, cons_rate, cons_T, cons_E = [], [], [], []
    for j in range(J):
        T_hit = mu[j] * (cfg.C / GHZ) * cp.inv_pos(f_ecs[j] - fhat_g)
        if mu[j] == 1:
            T_j = T_hit                                   # cached: ECS time only
        else:
            T_un  = beta[j] * (cfg.C / GHZ) * cp.inv_pos(f_un[j] - fhat_g)
            T_off = (1 - beta[j]) * (cfg.C / GHZ) * cp.inv_pos(f_ecs[j] - fhat_g)
            # keep the squared term O(1): square(f) with the GHZ^2 folded
            # into the coefficient, never square(1e9 * f) (values ~1e17
            # inside the solver wreck interior-point conditioning)
            E_cp  = beta[j] * (cfg.theta * cfg.C / 2 * GHZ**2) * cp.square(f_un[j] - fhat_g)
            if a[j] - c_pen / (2 * np.sqrt(b_hat[j])) > a[j] / 2:   # SCA bound usable
                R_lb = (a[j] * b[j]
                        - c_pen * (np.sqrt(b_hat[j]) / 2 + b[j] / (2 * np.sqrt(b_hat[j]))))
                cons_rate += [R_lb >= cp.inv_pos(tau[j]),  # (18a), rate in Mbit/s
                              R_lb >= R_min_m]             # (11e)
                T_co = (cfg.D / MBIT) * tau[j]
                E_cm = (1 - beta[j]) * p[j] * (cfg.D / MBIT) * tau[j]
            else:                                          # weak-SNR fallback
                T_co = (cfg.D / (a[j] * MBIT)) * cp.inv_pos(b[j])
                E_cm = ((1 - beta[j]) * p[j] * cfg.D / (a[j] * MBIT)) * cp.inv_pos(b[j])
            T_j = T_un + T_co + T_off
            cons_E += [E_cp + E_cm <= cfg.E_max]
        cons_T += [T_j <= cfg.T_max]
        T_list.append(T_j)

    obj = cp.sum(cp.hstack(T_list))
    base = [cp.sum(b) <= 1, b >= 1e-3,
            f_un  >= 2 * fhat_g, f_un  <= cfg.f_un_max / GHZ,
            f_ecs >= 2 * fhat_g, f_ecs <= cfg.F_ecs_max / GHZ,
            cp.sum(cp.multiply(mu + (1 - mu) * (1 - beta), f_ecs))
                <= cfg.F_ecs_max / GHZ] + cons_rate

    # CLARABEL first (accurate interior-point now that units are scaled);
    # SCS as backup with tightened accuracy. A solver can label a sloppy
    # answer "optimal" (SCS did: it handed cached users the bandwidth and
    # starved active ones, which set off a caching flip-flop in the AO
    # loop), so every solution must also pass a constraint-violation gate
    # before we trust it.
    for tier, cons in enumerate((base + cons_T + cons_E, base + cons_E, base)):
        prob = cp.Problem(cp.Minimize(obj), cons)
        for sname, solver_kw in (("CLARABEL", {"solver": cp.CLARABEL}),
                                 ("SCS", {"solver": cp.SCS, "eps": 1e-6,
                                          "max_iters": 20000})):
            try:
                prob.solve(**solver_kw)
            except Exception:
                continue
            if (b.value is None or prob.status is None
                    or "optimal" not in prob.status):
                continue
            viol = max(float(np.max(c.violation())) for c in cons)
            if viol > 1e-5:
                continue                      # sloppy solution -- reject
            return (np.asarray(b.value), GHZ * np.asarray(f_un.value),
                    GHZ * np.asarray(f_ecs.value),
                    f"tier{tier}/{sname}/{prob.status}")
    return None, None, None, "failed"


if __name__ == "__main__":
    import channels, sp1_beamforming as sp1
    H_rb, h_r = channels.gen_channels(seed=0)
    H_hat, h_hat = channels.estimate_channels(H_rb, h_r, seed=1000)
    eps = np.array([channels.uncertainty_radius(h_hat[:, j]) for j in range(cfg.J)])
    Psi_r = np.eye(cfg.N, dtype=complex)
    Psi_t = np.eye(cfg.N, dtype=complex)
    p = np.full(cfg.J, cfg.P_max)
    W = sp1.solve_beamforming(H_hat, h_hat, Psi_r, Psi_t, p, eps)
    mu = np.zeros(cfg.J, dtype=int); mu[:5] = 1
    beta = np.zeros(cfg.J)
    b, f_un, f_ecs, status = solve_commcomp(W, H_hat, h_hat, Psi_r, Psi_t, mu, beta, p, eps)
    print("status:", status, "| sum b =", round(float(b.sum()), 4))
    print("b:", np.round(b, 3))
    print("f_un (GHz): ", np.round(f_un / 1e9, 3))
    print("f_ecs (GHz):", np.round(f_ecs / 1e9, 3))
