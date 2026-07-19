# H_rb ∈ ℂ^(M×N) — RIS - BS channel
# h_rj ∈ ℂ^(N×1) for each user j - stack as h_r ∈ ℂ^(N×J) — user - RIS
# No direct UN→BS link (paper says it's blocked).

# paper gives no channel details

import numpy as np
import config as cfg   #pull my constants.

#  Path loss (linear gain)
def path_loss(d, alpha, PL0_dB=-30.0):
    PL_dB = PL0_dB - 10*alpha*np.log10(d)   # gain in dB (negative)
    return 10**(PL_dB/10)                    # linear power gain
# Why: turns distance - how much the signal weakens. when it travels from node to RIS.

# Rician fading
# The Problem It Models:
# When a signal travels wirelessly, it doesn't arrive as one clean copy. It arrives as:
# 1. One STRONG direct signal (Line-of-Sight, LoS)
#    - Travels straight from sender to receiver
   
# 2. Many WEAK scattered signals (Non-Line-of-Sight, NLoS)
#    - Bounce off buildings, walls, ground
#    - Arrive slightly delayed, from different angles

# Two Types of Fading:
# Rayleigh Fading (no direct path):
# Rician Fading (has direct path):

# The "K-factor" (Rician Factor) measures the ratio of the power in the direct path to the power in the scattered paths.
# K = (power of direct signal) / (power of scattered signals)

# Rician fading = Talking to someone in a room
# ├─ You hear them directly (LoS, strong)
# ├─ You also hear faint echoes off walls (scattered)
# └─ K-factor = how much louder the direct voice is vs echoes

# Rayleigh fading = Talking around a corner
# ├─ Can't hear directly
# └─ Only echoes reach you (weaker, less reliable)

def rician(rows, cols, K=3.0, rng=None):
    los  = np.ones((rows, cols), dtype=complex)          # LoS part
    nlos = (rng.standard_normal((rows, cols)) + 1j*rng.standard_normal((rows, cols))) / np.sqrt(2)
    return np.sqrt(K/(K+1))*los + np.sqrt(1/(K+1))*nlos

# Node placement
def place_nodes(rng):
    BS  = np.array([0.0, 0.0])  # BS at origin (0,0)
    RIS = np.array([50.0, 10.0]) #RIS 50 m right, 10 m up.
    users = np.zeros((cfg.J, 2)) # Users ~40–60 m away
    users[:cfg.Jr, 0] = rng.uniform(40, 60, cfg.Jr)   # reflection users
    users[:cfg.Jr, 1] = rng.uniform(-20, -10, cfg.Jr)
    users[cfg.Jr:, 0] = rng.uniform(40, 60, cfg.Jt)   # transmission users
    users[cfg.Jr:, 1] = rng.uniform(10, 20, cfg.Jt)
    return BS, RIS, users
# fixes geometry - distances - path loss. First Jr rows = reflection side, rest = transmission side (matches paper's split)


# Main generator
def gen_channels(seed=0):
    # numpy's modern random-number generator factory
    rng = np.random.default_rng(seed)
    BS, RIS, users = place_nodes(rng)

    # RIS - BS  (M x N)
    d_rb = np.linalg.norm(RIS - BS)
    H_rb = np.sqrt(path_loss(d_rb, 2.2)) * rician(cfg.M, cfg.N, 3.0, rng)

    # users - RIS  (N x J)
    h_r = np.zeros((cfg.N, cfg.J), dtype=complex) #numbers have real + imaginary parts 
    for j in range(cfg.J):
        d = np.linalg.norm(users[j] - RIS)
        h_r[:, j] = np.sqrt(path_loss(d, 2.5)) * rician(cfg.N, 1, 3.0, rng).ravel()

    return H_rb, h_r #H_rb = signal path RIS → BS. h_r = path users - RIS. No direct user - BS (blocked).

if __name__ == "__main__":
    H_rb, h_r = gen_channels(seed=0)
    print("H_rb", H_rb.shape, "| h_r", h_r.shape)   # expect (2,4) | (4,15)