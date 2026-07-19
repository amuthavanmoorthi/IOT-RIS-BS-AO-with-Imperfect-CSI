# SP5 -- active STAR-RIS beamforming via fractional programming (Eq 22-29)
# under imperfect CSI.
#
# Same FP machinery as the baseline (Lagrangian dual transform + quadratic
# transform -> closed-form diagonal QCQP + power bisection). The only
# change: the per-user signal term "sig" used to build gamma_j (Eq 25) and
# rho_j (Eq 26) at each linearization point is now WORST-CASE-ADJUSTED --
# same reverse-triangle-inequality margin as rate.py, but applied to the
# complex signal: its magnitude is shrunk along its OWN phase, which is
# exactly the adversarial direction that minimizes |sig| for a bounded
# error on h_r. eps_j = 0 recovers the baseline exactly.

import numpy as np
import config as cfg
from rate import sigma0_2, N0, margin_factor


def _coeffs(users, W, H_rb_hat, h_r_hat, b, p):
    """Per-user coefficients built from the ESTIMATED channel."""
    A, D, AW, ROW = [], [], [], []
    for j in users:
        row = W[:, j].conj() @ H_rb_hat
        A.append(np.sqrt(p[j]) * row * h_r_hat[:, j])
        D.append(sigma0_2 * np.abs(row) ** 2)
        AW.append(np.linalg.norm(W[:, j]) ** 2 * cfg.B * b[j] * N0)
        ROW.append(row)
    return A, D, AW, ROW


def _robust_sig(a, psi_cur, row, p_j, eps_j):
    """sig = a^T psi_cur, magnitude eroded by the outage-calibrated CSI-error
    margin along its own phase (the adversarial direction, scaled by the
    probability that a random error actually points there)."""
    sig_hat = a @ psi_cur
    margin  = margin_factor() * np.sqrt(p_j) * np.linalg.norm(row * psi_cur) * eps_j
    mag = np.abs(sig_hat)
    if mag <= margin or mag < 1e-30:
        return 0.0
    return sig_hat * (1 - margin / mag)


def _side_terms(psi_cur, A, D, AW, ROW, p_users, eps_users):
    """FP auxiliaries (25)-(26) at the current point -> kappa, q, w for this side."""
    kappa = np.zeros(cfg.N, dtype=complex)
    q     = np.zeros(cfg.N)
    w     = np.zeros(cfg.N)
    for a, d, aw, row, p_j, eps_j in zip(A, D, AW, ROW, p_users, eps_users):
        sig   = _robust_sig(a, psi_cur, row, p_j, eps_j)
        denom = np.sum(d * np.abs(psi_cur) ** 2) + aw
        gamma = np.abs(sig) ** 2 / denom          # Eq 25 (robust)
        g     = np.sqrt(1 + gamma)
        rho   = g * sig / denom                   # Eq 26 (robust)
        kappa += g * np.conj(rho) * a
        q     += np.abs(rho) ** 2 * d
        w     += d
    return kappa, q, w


def solve_ris(W, H_rb_hat, h_r_hat, Psi_r, Psi_t, b, p, eps):
    sides = []
    for users, Psi in ((range(cfg.Jr), Psi_r), (range(cfg.Jr, cfg.J), Psi_t)):
        psi_cur = np.diag(Psi).copy()
        A, D, AW, ROW = _coeffs(users, W, H_rb_hat, h_r_hat, b, p)
        p_users   = [p[j] for j in users]
        eps_users = [eps[j] for j in users]
        kappa, q, w = _side_terms(psi_cur, A, D, AW, ROW, p_users, eps_users)
        sides.append((kappa, q, w, psi_cur))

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
    H_hat, h_hat = channels.estimate_channels(H_rb, h_r, seed=1000)
    eps = np.array([channels.uncertainty_radius(h_hat[:, j]) for j in range(cfg.J)])
    Psi_r = np.eye(cfg.N, dtype=complex)
    Psi_t = np.eye(cfg.N, dtype=complex)
    p = np.full(cfg.J, cfg.P_max)
    b = np.full(cfg.J, 1.0 / cfg.J)
    W = sp1.solve_beamforming(H_hat, h_hat, Psi_r, Psi_t, p, eps)

    def avg_gamma(Pr, Pt):
        gs = []
        for j in range(cfg.J):
            Psi = Pr if j < cfg.Jr else Pt
            gs.append(rate.robust_snr(W[:, j], H_hat, h_hat[:, j], Psi, p[j], b[j], eps[j]))
        return np.mean(gs)

    g0 = avg_gamma(Psi_r, Psi_t)
    Psi_r, Psi_t, status = solve_ris(W, H_hat, h_hat, Psi_r, Psi_t, b, p, eps)
    g1 = avg_gamma(Psi_r, Psi_t)
    print("status:", status)
    print(f"avg gamma (robust)  before={g0:.3e}  after={g1:.3e}  gain={g1/g0:.1f}x")
