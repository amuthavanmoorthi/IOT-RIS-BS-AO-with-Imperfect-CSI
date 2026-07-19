# SP5 -- active STAR-RIS beamforming via fractional programming (Eq 22-29)
#
# Lagrangian dual transform + quadratic transform give the auxiliaries
# gamma (Eq 25) and rho (Eq 26); the surrogate (Eq 23) is concave in
# (psi_r, psi_t) jointly, maximized under the SHARED power budget
# (28b)/(11j) coupling both sides.  (The paper prints (28b) with ">=",
# an obvious typo for "<=".)
#
# Because every matrix in (27) is diagonal, the QCQP (28) separates per
# element and has a closed-form solution:
#     psi_n(lambda) = conj(kappa_n) / (q_n + lambda * w_n)
# with kappa_n = sum_j g_j conj(rho_j) a_{j,n},  q_n = sum_j |rho_j|^2 d_{j,n},
# w_n = sum_j d_{j,n}, and lambda >= 0 bisected so the power budget holds.
# This replaces the generic CVXPY/SCS solve, which failed at N >= 64.
# Projection (29) is just the polar form of psi, so diag(psi) is Psi = A*Phi.

import numpy as np
import config as cfg
from rate import sigma0_2, N0


def _coeffs(users, W, H_rb, h_r, b, p):
    """Per-user physical coefficients: signal vector a, RIS-noise weights d, AWGN."""
    A, D, AW = [], [], []
    for j in users:
        row = W[:, j].conj() @ H_rb
        A.append(np.sqrt(p[j]) * row * h_r[:, j])
        D.append(sigma0_2 * np.abs(row) ** 2)
        AW.append(np.linalg.norm(W[:, j]) ** 2 * cfg.B * b[j] * N0)
    return A, D, AW


def _side_terms(psi_cur, A, D, AW):
    """FP auxiliaries (25)-(26) at the current point -> kappa, q, w for this side."""
    kappa = np.zeros(cfg.N, dtype=complex)
    q     = np.zeros(cfg.N)
    w     = np.zeros(cfg.N)
    for a, d, aw in zip(A, D, AW):
        sig   = a @ psi_cur
        denom = np.sum(d * np.abs(psi_cur) ** 2) + aw
        gamma = np.abs(sig) ** 2 / denom          # Eq 25
        g     = np.sqrt(1 + gamma)
        rho   = g * sig / denom                   # Eq 26
        kappa += g * np.conj(rho) * a
        q     += np.abs(rho) ** 2 * d
        w     += d
    return kappa, q, w


def solve_ris(W, H_rb, h_r, Psi_r, Psi_t, b, p):
    sides = []
    for users, Psi in ((range(cfg.Jr), Psi_r), (range(cfg.Jr, cfg.J), Psi_t)):
        psi_cur = np.diag(Psi).copy()
        A, D, AW = _coeffs(users, W, H_rb, h_r, b, p)
        sides.append(_side_terms(psi_cur, A, D, AW) + (psi_cur,))

    tiny = 1e-30

    def psi_of(lam):
        return [np.conj(k) / (q + lam * w + tiny) for k, q, w, _ in sides]

    def power(psis):
        return sum(np.sum(w * np.abs(ps) ** 2)
                   for (k, q, w, _), ps in zip(sides, psis))

    psis = psi_of(0.0)                            # unconstrained optimum
    if power(psis) > cfg.P_R_max:                 # activate (28b) via bisection
        lo, hi = 0.0, 1.0
        while power(psi_of(hi)) > cfg.P_R_max:
            hi *= 10
            if hi > 1e30:
                break
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if power(psi_of(mid)) > cfg.P_R_max:
                lo = mid
            else:
                hi = mid
        psis = psi_of(hi)

    return np.diag(psis[0]), np.diag(psis[1]), "closed-form"


if __name__ == "__main__":
    import channels, sp1_beamforming as sp1, rate
    H_rb, h_r = channels.gen_channels(seed=0)
    Psi_r = np.eye(cfg.N, dtype=complex)
    Psi_t = np.eye(cfg.N, dtype=complex)
    p = np.full(cfg.J, cfg.P_max)
    b = np.full(cfg.J, 1.0 / cfg.J)
    W = sp1.solve_beamforming(H_rb, h_r, Psi_r, Psi_t, p)

    def avg_gamma(Pr, Pt):
        gs = []
        for j in range(cfg.J):
            Psi = Pr if j < cfg.Jr else Pt
            gs.append(rate.snr(W[:, j], H_rb, h_r[:, j], Psi, p[j], b[j]))
        return np.mean(gs)

    g0 = avg_gamma(Psi_r, Psi_t)
    Psi_r, Psi_t, status = solve_ris(W, H_rb, h_r, Psi_r, Psi_t, b, p)
    g1 = avg_gamma(Psi_r, Psi_t)
    print("status:", status)
    print(f"avg gamma  before={g0:.3e}  after={g1:.3e}  gain={g1/g0:.1f}x")
