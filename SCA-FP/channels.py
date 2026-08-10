# True channel (same physical model as the perfect-CSI baseline) plus the
# estimated channel the SCA/FP solvers actually optimize against.
#
# Simulation architecture:
#   1. gen_channels()      -> the TRUE channel (nature; unknown to the BS)
#   2. estimate_channels() -> the ESTIMATE h_hat = h_true + e,
#                             ||e|| = kappa_csi * ||h_true||   (config.kappa_csi)
#   The solvers (sp1, sp4, sp5) only ever see h_hat and its uncertainty
#   radius eps_h = kappa_csi * ||h_hat||. The true channel is used only to
#   score the achieved latency/rate at the end -- that's how we check
#   whether the robust design still meets R_min despite never knowing
#   h_true exactly.
#
# Only the per-user links h_r carry estimation error. The RIS-BS link H_rb
# is quasi-static installed infrastructure, re-estimated on a much longer
# timescale, and is treated as perfectly known -- consistent with the
# paper's CSI model (Sec. II-B) and with the margin in rate.py, which
# guards the h_r error only.

import numpy as np
import config as cfg


def path_loss(d, alpha, PL0_dB=-30.0):
    PL_dB = PL0_dB - 10*alpha*np.log10(d)
    return 10**(PL_dB/10)


def rician(rows, cols, K=3.0, rng=None):
    los  = np.ones((rows, cols), dtype=complex)
    nlos = (rng.standard_normal((rows, cols)) + 1j*rng.standard_normal((rows, cols))) / np.sqrt(2)
    return np.sqrt(K/(K+1))*los + np.sqrt(1/(K+1))*nlos


def place_nodes(rng):
    BS  = np.array([0.0, 0.0])
    RIS = np.array([50.0, 10.0])
    users = np.zeros((cfg.J, 2))
    users[:cfg.Jr, 0] = rng.uniform(40, 60, cfg.Jr)
    users[:cfg.Jr, 1] = rng.uniform(-20, -10, cfg.Jr)
    users[cfg.Jr:, 0] = rng.uniform(40, 60, cfg.Jt)
    users[cfg.Jr:, 1] = rng.uniform(10, 20, cfg.Jt)
    return BS, RIS, users


def gen_channels(seed=0): #It is the truth channel, unknown to the solvers. The solvers only see the estimated channel.
    """TRUE channel -- ground truth, unknown to the BS/solvers."""
    rng = np.random.default_rng(seed)
    BS, RIS, users = place_nodes(rng)

    d_rb = np.linalg.norm(RIS - BS)
    H_rb = np.sqrt(path_loss(d_rb, 2.2)) * rician(cfg.M, cfg.N, 3.0, rng)

    h_r = np.zeros((cfg.N, cfg.J), dtype=complex)
    for j in range(cfg.J):
        d = np.linalg.norm(users[j] - RIS)
        h_r[:, j] = np.sqrt(path_loss(d, 2.5)) * rician(cfg.N, 1, 3.0, rng).ravel()

    return H_rb, h_r


def _add_error(h_true, kappa, rng):
    """h_hat = h_true + e  with ||e|| = kappa * ||h_true|| (random direction)."""
    if kappa <= 0:
        return h_true.copy()
    e = rng.standard_normal(h_true.shape) + 1j*rng.standard_normal(h_true.shape)
    e *= kappa * np.linalg.norm(h_true) / np.linalg.norm(e)
    return h_true + e


def estimate_channels(H_rb, h_r, kappa_csi=None, seed=1000): #corrupts h_r by the config's kappa_csi. The solvers only see the estimated channel, not the true channel.
   
    """PAPER Eq. (9) -- imperfect CSI model  h_r,j = h_hat_r,j + e_j.

    ESTIMATED channel -- what the solvers actually use. kappa_csi=0 -> exact (baseline).

    H_rb is returned uncorrupted: the RIS-BS link is quasi-static and known
    (see module docstring); only the per-user links h_r carry the error the
    robustness margin guards."""

    kappa = cfg.kappa_csi if kappa_csi is None else kappa_csi
    rng = np.random.default_rng(seed)
    H_rb_hat = H_rb.copy()
    h_r_hat  = np.zeros_like(h_r)
    for j in range(cfg.J):
        h_r_hat[:, j] = _add_error(h_r[:, j], kappa, rng)
    return H_rb_hat, h_r_hat


def uncertainty_radius(h_hat, kappa_csi=None): #gives the ball radius each robust subproblem guards against.
    """PAPER Eq. (9), error-bound half: eps_j = kappa * ||h_hat_r,j||.

    The ball radius the robust solvers guard against; feeds t* eps_j ||u||
    in Eq. (14) and the diagonal loading p_j (t* eps_j)^2 in Eq. (17).
    """
    kappa = cfg.kappa_csi if kappa_csi is None else kappa_csi
    return kappa * np.linalg.norm(h_hat)


if __name__ == "__main__":
    H_rb, h_r = gen_channels(seed=0)
    H_hat, h_hat = estimate_channels(H_rb, h_r, seed=1000)
    err_H  = np.linalg.norm(H_hat - H_rb) / np.linalg.norm(H_rb)
    err_h0 = np.linalg.norm(h_hat[:, 0] - h_r[:, 0]) / np.linalg.norm(h_r[:, 0])
    print("H_rb", H_rb.shape, "| relative CSI error:", f"{err_H:.3f}", "(expected: 0 -- known link)")
    print("h_r[:,0] relative CSI error:", f"{err_h0:.3f}", "(target:", cfg.kappa_csi, ")")
    print("uncertainty radius eps_h for user 0:", uncertainty_radius(h_hat[:, 0]))
