# SP1 -- Robust MMSE receiver w_j under imperfect CSI (extends Eq 13).
#
# The baseline builds w_j from the TRUE effective channel. Here we only
# have h_rj_hat (the estimate) plus its uncertainty radius eps_j. The
# standard fix from robust-beamforming theory is DIAGONAL LOADING: inflate
# the interference-plus-noise covariance before inverting, so the receiver
# doesn't overfit to a possibly-wrong channel estimate. eps_j = 0 recovers
# the baseline's closed-form MMSE exactly.
#
# Honest note: the textbook worst-case-optimal loading level needs a 1-D
# secular-equation bisection (Vorobyov, Gershman & Luo, 2003). We use the
# simpler, widely-used proxy load = p * eps_j^2 (same units as the signal
# covariance term p*|h|^2) -- standard practice when eps_j is small.

import numpy as np
import config as cfg
from rate import sigma0_2, N0, margin_factor


def mmse_w(H_rb_hat, h_rj_hat, Psi, p, eps_j=0.0):
    """PAPER Eq. (16)-(17) -- robust MMSE receive beamformer.

    w_j  ~  Z_j^-1 h_hat_j                                          (16)
    Z_j  =  p_j h_hat_j h_hat_j^H + sigma_0^2 H_rb Psi Psi^H H_rb^H
            + [ N_0 + p_j (t* eps_j)^2 ] I_M                        (17)
    The loading term p_j (t* eps_j)^2 is the robustness addition; it
    vanishes at kappa = 0, recovering the baseline's MMSE receiver.
    """
    h_j_hat = H_rb_hat @ Psi @ h_rj_hat
    load = p * (margin_factor() * eps_j) ** 2       # outage-calibrated loading # Margined bound on the CSI error radius ||e|| <= eps_j = kappa_csi * ||h_r_hat||. (diagonal loading
    R = (p * np.outer(h_j_hat, h_j_hat.conj())
         + sigma0_2 * (H_rb_hat @ Psi @ Psi.conj().T @ H_rb_hat.conj().T)
         + N0 * np.eye(cfg.M)
         + load * np.eye(cfg.M))                    # diagonal loading (robustness)
    w = np.linalg.solve(R, h_j_hat) * np.sqrt(p)
    return w / np.linalg.norm(w)


def solve_beamforming(H_rb_hat, h_r_hat, Psi_r, Psi_t, p, eps=None):
    """PAPER Eq. (15) -- SP1, receive beamforming design.

    min_{w_j} sum_j T_j^tot(w_j)  s.t. (10b),(10c),(10f),(10g).
    Solved in closed form per user by the loaded MMSE receiver (16)-(17).

    eps: per-user uncertainty radii (array of J); None -> no robustness margin.
    """
    W = np.zeros((cfg.M, cfg.J), dtype=complex)
    eps = np.zeros(cfg.J) if eps is None else eps
    for j in range(cfg.J):
        Psi = Psi_r if j < cfg.Jr else Psi_t
        W[:, j] = mmse_w(H_rb_hat, h_r_hat[:, j], Psi, p[j], eps[j])
    return W


if __name__ == "__main__":
    import channels
    H_rb, h_r = channels.gen_channels(seed=0)
    H_hat, h_hat = channels.estimate_channels(H_rb, h_r, seed=1000)
    eps = np.array([channels.uncertainty_radius(h_hat[:, j]) for j in range(cfg.J)])
    Psi_r = np.eye(cfg.N, dtype=complex)
    Psi_t = np.eye(cfg.N, dtype=complex)
    p = np.full(cfg.J, cfg.P_max)

    W0 = solve_beamforming(H_hat, h_hat, Psi_r, Psi_t, p, eps=None)   # no loading
    W1 = solve_beamforming(H_hat, h_hat, Psi_r, Psi_t, p, eps=eps)    # robust loading
    print("W", W1.shape, "| ||w_0|| =", np.linalg.norm(W1[:, 0]))
    print("beamformer shift from loading (user 0):",
          np.linalg.norm(W1[:, 0] - W0[:, 0]))
