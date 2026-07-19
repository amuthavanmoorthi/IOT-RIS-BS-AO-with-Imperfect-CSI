# SP4 -- joint communication & computation optimization (paper Eq 16-21)
#
# Variables (Sec III-D): b_j (bandwidth), f_un_j and f_ecs_j (processing
# rates). p_j is kept at P_max: latency strictly decreases with p while the
# energy budget (11d) is enforced through tau below, so the paper's p-update
# (19) reduces to the cap whenever (11d) is slack.
#
# Paper pieces implemented:
#   V_j ~ 1 (Eq 16), the bound sqrt(b) <= sqrt(bh)/2 + b/(2 sqrt(bh)) giving
#   an affine rate lower bound R_lb (the paper's B_j^(i)), 1/R <= tau (18a),
#   energy (19) with p fixed, objective (20a)/(21a), constraints
#   (21b)=(11b), (11c), (11e), (11f), (11h) boxes.
# gamma_j is evaluated at the current iterate b_hat -- the AO loop plays the
# role of the SCA outer iteration, re-linearizing every pass.
#
# Users whose SNR is too weak for the FBL bound to stay positive fall back to
# the plain linear-rate model T_co = D/(a_j b_j) so the subproblem never goes
# infeasible just because one benchmark scheme (e.g. random phase) has a bad
# channel.

import cvxpy as cp
import numpy as np
import config as cfg
import rate

GHZ = 1e9   # solve f in GHz for conditioning


def solve_commcomp(W, H_rb, h_r, Psi_r, Psi_t, mu, beta, p, b_cur=None):
    J = cfg.J
    fhat_g = cfg.fhat_un / GHZ
    if b_cur is None:
        b_cur = np.full(J, 1.0 / J)
    b_hat = np.maximum(np.asarray(b_cur, float), 1.0 / (2 * J))  # keep SCA point off the floor

    # rate slope a_j = (B/ln2) ln(1+gamma_j) at the current iterate
    a = np.zeros(J)
    for j in range(J):
        Psi = Psi_r if j < cfg.Jr else Psi_t
        g = rate.snr(W[:, j], H_rb, h_r[:, j], Psi, p[j], b_hat[j])
        a[j] = (cfg.B / np.log(2)) * np.log(1 + g)
    a = np.maximum(a, 1.0)
    c_pen = (cfg.B / np.log(2)) * rate.Qinv(cfg.eps) / np.sqrt(cfg.eta * cfg.B)

    b     = cp.Variable(J, nonneg=True)
    tau   = cp.Variable(J, nonneg=True)   # tau_j >= 1/R_j  (18a)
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
            E_cp  = beta[j] * (cfg.theta * cfg.C / 2) * cp.square(GHZ * (f_un[j] - fhat_g))
            if a[j] - c_pen / (2 * np.sqrt(b_hat[j])) > a[j] / 2:   # FBL bound usable
                R_lb = (a[j] * b[j]
                        - c_pen * (np.sqrt(b_hat[j]) / 2 + b[j] / (2 * np.sqrt(b_hat[j]))))
                cons_rate += [R_lb >= cp.inv_pos(tau[j]),  # (18a)
                              R_lb >= cfg.R_min]           # (11e)
                T_co = cfg.D * tau[j]
                E_cm = (1 - beta[j]) * p[j] * cfg.D * tau[j]          # (8) via tau
            else:                                          # weak-SNR fallback
                T_co = (cfg.D / a[j]) * cp.inv_pos(b[j])
                E_cm = ((1 - beta[j]) * p[j] * cfg.D / a[j]) * cp.inv_pos(b[j])
            T_j = T_un + T_co + T_off                      # (20a)
            cons_E += [E_cp + E_cm <= cfg.E_max]           # (11d)/(19)
        cons_T += [T_j <= cfg.T_max]                       # (21b)
        T_list.append(T_j)

    obj = cp.sum(cp.hstack(T_list))
    base = [cp.sum(b) <= 1, b >= 1e-3,                     # (11f)
            f_un  >= 2 * fhat_g, f_un  <= cfg.f_un_max / GHZ,
            f_ecs >= 2 * fhat_g, f_ecs <= cfg.F_ecs_max / GHZ,   # (11h)
            cp.sum(cp.multiply(mu + (1 - mu) * (1 - beta), f_ecs))
                <= cfg.F_ecs_max / GHZ] + cons_rate        # (11c)

    # feasibility tiers: full -> drop (21b) -> drop (21b)+(11d)
    for cons in (base + cons_T + cons_E, base + cons_E, base):
        prob = cp.Problem(cp.Minimize(obj), cons)
        try:
            prob.solve()
        except Exception:
            continue
        if b.value is not None and prob.status is not None and "optimal" in prob.status:
            return (np.asarray(b.value), GHZ * np.asarray(f_un.value),
                    GHZ * np.asarray(f_ecs.value), prob.status)
    return None, None, None, "failed"


if __name__ == "__main__":
    import channels, sp1_beamforming as sp1
    H_rb, h_r = channels.gen_channels(seed=0)
    Psi_r = np.eye(cfg.N, dtype=complex)
    Psi_t = np.eye(cfg.N, dtype=complex)
    p = np.full(cfg.J, cfg.P_max)
    W = sp1.solve_beamforming(H_rb, h_r, Psi_r, Psi_t, p)
    mu = np.zeros(cfg.J, dtype=int); mu[:5] = 1
    beta = np.zeros(cfg.J)
    b, f_un, f_ecs, status = solve_commcomp(W, H_rb, h_r, Psi_r, Psi_t, mu, beta, p)
    print("status:", status, "| sum b =", round(float(b.sum()), 4))
    print("b:", np.round(b, 3))
    print("f_un (GHz): ", np.round(f_un / 1e9, 3))
    print("f_ecs (GHz):", np.round(f_ecs / 1e9, 3))
