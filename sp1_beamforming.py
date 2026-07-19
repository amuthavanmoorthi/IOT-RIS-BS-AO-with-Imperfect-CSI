#  MMSE receiver w_j (Eq 13), closed-form (no solver)

import numpy as np
import config as cfg
from rate import sigma0_2, N0      # reuse noise powers

# Per-user MMSE beamformer (Eq 13)
def mmse_w(H_rb, h_rj, Psi, p):
    h_j = H_rb @ Psi @ h_rj                              # effective channel (M,)
    R = (p * np.outer(h_j, h_j.conj())                   # signal term
         + sigma0_2 * (H_rb @ Psi @ Psi.conj().T @ H_rb.conj().T)  # amplified RIS noise
         + N0 * np.eye(cfg.M))                           # BS noise
    w = np.linalg.solve(R, h_j) * np.sqrt(p)             # R^-1 h_j sqrt(p)
    return w / np.linalg.norm(w)                         # ||w||=1  (constraint 11i)

# builds the noise+interference covariance R, inverts it onto the channel — the receiver that maximizes each user's SNR. Last line enforces unit norm.


#  All-users wrapper  (uses Psi_r for reflection, Psi_t for transmission)
def solve_beamforming(H_rb, h_r, Psi_r, Psi_t, p):
    W = np.zeros((cfg.M, cfg.J), dtype=complex)
    for j in range(cfg.J):
        Psi = Psi_r if j < cfg.Jr else Psi_t            # first Jr = reflection
        W[:, j] = mmse_w(H_rb, h_r[:, j], Psi, p[j])
    return W

# returns W (M×J), one beamformer column per user, picking the correct RIS side.

if __name__ == "__main__":
    import channels
    H_rb, h_r = channels.gen_channels(seed=0)
    Psi_r = np.eye(cfg.N, dtype=complex)
    Psi_t = np.eye(cfg.N, dtype=complex)
    p = np.full(cfg.J, cfg.P_max)
    W = solve_beamforming(H_rb, h_r, Psi_r, Psi_t, p)
    print("W", W.shape, "| ||w_0|| =", np.linalg.norm(W[:, 0]))

# W (2, 15) = one beamformer per user, and ||w_0|| = 1.0 confirms the unit-norm constraint (11i) holds.