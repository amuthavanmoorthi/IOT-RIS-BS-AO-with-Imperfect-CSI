# Robust rate / SNR under imperfect CSI (extends ../rate.py, Eq 2/4/5).
#
# Model: only the user<->RIS link h_r carries bounded estimation error,
#   h_r = h_r_hat + e,  ||e|| <= eps_j = kappa_csi * ||h_r_hat||.
# The RIS<->BS link H_rb is treated as known accurately -- it's fixed
# installed infrastructure, estimated rarely, unlike the per-user links
# which move and must be re-estimated every slot.
#
# Worst-case signal bound (reverse triangle inequality on the linear term
# w^H G_j e, where G_j = H_rb_hat @ Psi):
#   |w^H h_eff| >= |w^H G_j h_rj_hat| - ||w^H G_j|| * eps_j  =: sig_lb (clipped >= 0)
# This SOC-representable bound is what SCA/FP optimize against instead of
# the (unknown) true channel -- eps_j = 0 recovers the baseline exactly.

import numpy as np
from scipy.special import ndtri
import config as cfg

sigma0_2 = 10**(cfg.sigma0_dBm/10)/1000   # RIS dynamic noise (W)
N0       = 10**(cfg.sigmab_dBm/10)/1000   # BS noise (W)
WORST_CASE = False   # when True, use t=1 (no calibration) instead of t*

def Qinv(e):
    return ndtri(1 - e)


def margin_factor():
    """PAPER Eq. (13) -- outage-calibrated margin factor t*.

    t* = sqrt(1 - p_out^(1/(N-1))), obtained by setting the right-hand
    side of Lemma 1 / Eq. (12), Pr{|u^H e| > t eps ||u||} = (1-t^2)^(N-1),
    equal to p_out and solving for t.

    The worst case (t=1) assumes the error vector aligns exactly with the
    beamformed direction -- for a random error on the eps-ball that event
    has probability ~0 at N=32, and designing against it starves users.
    t is calibrated so the margin is exceeded with probability <= p_out."""

    if WORST_CASE: # which force return 1.0 when flipped on.
        return 1.0
    return np.sqrt(1 - cfg.p_out ** (1.0 / (cfg.N - 1)))  #Margin factor $t^*$ (Eq. 13)


# Margined bound on the CSI error radius ||e|| <= eps_j = kappa_csi * ||h_r_hat||.
def robust_sig_lb(w, H_rb_hat, h_rj_hat, Psi, eps_j):
    """PAPER Eq. (14) -- margined signal lower bound s_j^lb.

    s_j^lb = [ |u^H h_hat_r,j| - t* eps_j ||u|| ]^+  with u^H = w^H H_rb Psi.
    Follows from the triangle inequality Eq. (11) with the worst-case term
    eps_j||u|| scaled down by t* from Eq. (13). The max(0, .) is the []^+.
    """
    G   = H_rb_hat @ Psi                  # (M,N) effective RIS-BS+phase matrix (known)
    row = w.conj() @ G                    # (N,) = w^H G_j
    sig_hat = row @ h_rj_hat              # nominal signal (uses the estimate)
    margin  = margin_factor() * np.linalg.norm(row) * eps_j
    return max(0.0, np.abs(sig_hat) - margin)


def robust_snr(w, H_rb_hat, h_rj_hat, Psi, p, b, eps_j):
    """PAPER Eq. (2)/(4) with the margined signal Eq. (14) substituted.

    gamma_hat_j = (s_j^lb)^2 p_j / ( ||w^H H_rb Psi||^2 sigma_0^2
                                     + ||w||^2 B b_j N_0 ).
    Noise terms are the nominal ones from (2)/(4); only the signal
    amplitude is replaced by its robust lower bound.
    """
    sig_lb    = robust_sig_lb(w, H_rb_hat, h_rj_hat, Psi, eps_j)
    amp_noise = np.linalg.norm(w.conj() @ H_rb_hat @ Psi)**2 * sigma0_2
    awgn      = np.linalg.norm(w)**2 * cfg.B * b * N0
    return (sig_lb**2) * p / (amp_noise + awgn)


def dispersion(g):
    """Channel dispersion V_j = 1 - (1+gamma_j)^-2, defined under PAPER Eq. (5)."""
    return 1 - 1/(1+g)**2


def rate(g, b):
    """PAPER Eq. (5) -- finite-blocklength (FBL) uplink rate.

    R_j = (B/ln2) [ b_j ln(1+gamma_j) - sqrt(b_j V_j / (eta B)) Q^-1(eps) ].
    The second term is the FBL penalty that URLLC's short packets incur;
    it vanishes only as the blocklength grows.
    """
    V = dispersion(g)
    shannon = b * np.log(1 + g)
    penalty = np.sqrt(b * V / (cfg.eta * cfg.B)) * Qinv(cfg.eps)
    return (cfg.B / np.log(2)) * (shannon - penalty)


def T_co(R, D=None):
    """Uplink transmission latency T_j^co = D / R_j (PAPER Sec. II-A, after Eq. 5)."""
    D = cfg.D if D is None else D
    return D / R


if __name__ == "__main__":
    import channels
    H_rb, h_r = channels.gen_channels(seed=0)
    H_hat, h_hat = channels.estimate_channels(H_rb, h_r, seed=1000)
    w    = np.ones(cfg.M, dtype=complex) / np.sqrt(cfg.M)
    Psi  = np.eye(cfg.N, dtype=complex)
    eps0 = channels.uncertainty_radius(h_hat[:, 0])

    g_nom = robust_snr(w, H_hat, h_hat[:, 0], Psi, p=cfg.P_max, b=1.0/cfg.J, eps_j=0.0)
    g_rob = robust_snr(w, H_hat, h_hat[:, 0], Psi, p=cfg.P_max, b=1.0/cfg.J, eps_j=eps0)
    print(f"gamma (eps=0, no robustness margin) = {g_nom:.3e}")
    print(f"gamma (robust, eps={eps0:.2e})       = {g_rob:.3e}")
    print(f"R (robust) = {rate(g_rob, b=1.0/cfg.J):.3e} bit/s")
