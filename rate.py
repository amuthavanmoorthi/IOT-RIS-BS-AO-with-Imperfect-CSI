# Eq 5 (finite-blocklength rate) + SNR (Eq 2/4) + T_co

import numpy as np
from scipy.special import ndtri   # for Q^-1
import config as cfg

# ndtri gives the inverse-Gaussian needed for Q⁻¹.

# Noise powers (convert dBm - Watts, once)
sigma0_2 = 10**(cfg.sigma0_dBm/10)/1000   # RIS dynamic noise (W)
N0       = 10**(cfg.sigmab_dBm/10)/1000   # BS noise (W)

# config stored noise in dBm; equations need linear Watts.

# Q-inverse : give the probability of error (ε), get the z-score that corresponds to it. For example, Qinv(1e-8) gives the z-score where only 1 in 100 million samples would be above it. This is used in Eq 5 to calculate the URLLC penalty term, which reduces the effective rate to account for the fact that we need extremely low error probabilities.
def Qinv(e):
    return ndtri(1 - e)        # Q^-1(e) = Phi^-1(1-e)
    # URLLC penalty term in Eq 5 uses Q⁻¹(ε) - URLLC start with a reliability requirement, not a cutoff (packer error must be 0.00001)

# SNR (Eq 2 / 4)
def snr(w, H_rb, h_rj, Psi, p, b):
    h_eff = H_rb @ Psi @ h_rj                         # effective channel (M,).  h_rj (user→RIS) → Psi (RIS bends it) → H_rb (RIS→BS)
    sig   = np.abs(w.conj() @ h_eff)**2 * p           # numerator
    amp_noise = np.linalg.norm(w.conj() @ H_rb @ Psi)**2 * sigma0_2  # amplified RIS noise.
    # active RIS amplifies the signal — but it also amplifies its own internal electrical noise. That extra noise rides along to the BS. Passive RIS doesn't have this.

    awgn      = np.linalg.norm(w)**2 * cfg.B * b * N0                # BS noise
    # AWGN = Additive White Gaussian Noise = the ordinary background static at the BS receiver (thermal noise). "Additive" = adds on top, "white" = all frequencies, "Gaussian" = bell-curve random.
   
    return sig / (amp_noise + awgn)

    # caller passes Psi_r for reflection users, Psi_t for transmission. The amp_noise term is the active-RIS penalty (the gap term later)


# Channel dispersion V_j + rate (Eq 5)
def dispersion(g):   #how unreliable/jittery the channel is at short packets
    return 1 - 1/(1+g)**2          # V_j = 1 - (1+gamma)^-2

def rate(g, b):
    V = dispersion(g)
    shannon = b * np.log(1 + g)      #maximum error-free rate a channel can carry          # ideal part
    penalty = np.sqrt(b * V / (cfg.eta * cfg.B)) * Qinv(cfg.eps)  # URLLC cost
    return (cfg.B / np.log(2)) * (shannon - penalty)        # R_j (bits/s)

# Uplink transmission latency T_co   #"Uplink" = device → network direction
def T_co(R, D=None):   # time to send the task data over the air, user - BS
    D = cfg.D if D is None else D
    return D / R                   # time = bits / rate
# Eq after (5), T_co = D_j / R_j.

#test
if __name__ == "__main__":
    import channels
    H_rb, h_r = channels.gen_channels(seed=0)
    w   = np.ones(cfg.M, dtype=complex) / np.sqrt(cfg.M)   # dummy beamformer
    Psi = np.eye(cfg.N, dtype=complex)                     # dummy RIS (no shaping)
    g = snr(w, H_rb, h_r[:, 0], Psi, p=cfg.P_max, b=1.0/cfg.J)
    R = rate(g, b=1.0/cfg.J)
    print(f"gamma={g:.3e}  R={R:.3e} bit/s  T_co={T_co(R)*1e3:.3f} ms")