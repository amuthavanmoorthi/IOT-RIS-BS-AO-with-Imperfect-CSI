# Algorithm 1 — Alternating Optimization (AO) loop.
# Ties all 5 sub-problems together and iterates until the total e2e
# latency stops improving (tol) or i > I_max.
#
# Order each iteration (paper's Algorithm 1):
#   1. w      -> sp1 (MMSE receiver)
#   2. mu     -> sp2 (greedy caching)
#   3. beta   -> sp3 (offloading)
#   4. (f,b,p)-> sp4 (comm+comp; we optimize b)
#   5. Psi    -> sp5 (active STAR-RIS beamforming)
#
# Schemes (for the benchmark figures):
#   'ARO' = Active RIS  + Optimal phase  (proposed)
#   'PRO' = Passive RIS + Optimal phase  (sp5 result projected to unit modulus)
#   'ARR' = Active RIS  + Random phase   (RIS never optimized)

import warnings
warnings.filterwarnings("ignore")          # silence SCS "inaccurate" chatter

import numpy as np
import config as cfg
import channels
import rate
import latency
import sp1_beamforming as sp1
import sp2_caching      as sp2
import sp3_offloading   as sp3
import sp4_commcomp     as sp4
import sp5_ris          as sp5


def compute_rates(W, H_rb, h_r, Psi_r, Psi_t, p, b):
    """Per-user finite-blocklength rate R_j (bits/s) for the current state."""
    R = np.zeros(cfg.J)
    for j in range(cfg.J):
        Psi = Psi_r if j < cfg.Jr else Psi_t
        g = rate.snr(W[:, j], H_rb, h_r[:, j], Psi, p[j], b[j])
        R[j] = rate.rate(g, b[j])
    return np.maximum(R, 1.0)               # floor avoids negative/zero rate blow-ups


def objective(beta, mu, R, f_un=None, f_ecs=None):
    """Total e2e latency summed over all users (seconds)."""
    T_co = cfg.D / R
    return float(np.sum(latency.total_latency(np.asarray(beta, float),
                                              np.asarray(mu, float), T_co,
                                              f_un, f_ecs)))


def _update_ris(scheme, W, H_rb, h_r, Psi_r, Psi_t, b, p):
    if scheme == "ARR":                     # random phase: never optimize
        return Psi_r, Psi_t
    Pr, Pt, _ = sp5.solve_ris(W, H_rb, h_r, Psi_r, Psi_t, b, p)
    if scheme == "PRO":                     # passive: drop amplification, keep phase
        Pr = np.diag(np.exp(1j * np.angle(np.diag(Pr))))
        Pt = np.diag(np.exp(1j * np.angle(np.diag(Pt))))
    return Pr, Pt


def run_ao(scheme="ARO", seed=0, max_iter=15, verbose=False):
    """Run the AO loop. Returns {'latency_ms', 'history'}."""
    rng = np.random.default_rng(seed)
    H_rb, h_r = channels.gen_channels(seed=seed)

    # --- initialize feasible point ---
    p     = np.full(cfg.J, cfg.P_max)
    b     = np.full(cfg.J, 1.0 / cfg.J)
    beta  = np.full(cfg.J, 0.5)
    mu    = np.zeros(cfg.J, dtype=int)
    f_un  = np.full(cfg.J, cfg.f_un_max)
    f_ecs = np.full(cfg.J, cfg.F_ecs_max / cfg.J)   # share ECS so (11c) holds
    Psi_r = np.diag(np.exp(1j * rng.uniform(0, 2*np.pi, cfg.N)))
    Psi_t = np.diag(np.exp(1j * rng.uniform(0, 2*np.pi, cfg.N)))

    # log the objective at the random initial point (Algorithm 1 line 1),
    # then warm-start the RIS once so the loop doesn't begin near zero rate
    W = sp1.solve_beamforming(H_rb, h_r, Psi_r, Psi_t, p)
    R0 = compute_rates(W, H_rb, h_r, Psi_r, Psi_t, p, b)
    history = [objective(beta, mu, R0, f_un, f_ecs) * 1e3]
    Psi_r, Psi_t = _update_ris(scheme, W, H_rb, h_r, Psi_r, Psi_t, b, p)

    prev = np.inf
    for it in range(max_iter):
        W = sp1.solve_beamforming(H_rb, h_r, Psi_r, Psi_t, p)        # 1
        R = compute_rates(W, H_rb, h_r, Psi_r, Psi_t, p, b)

        mu = sp2.solve_caching(beta, R, f_ecs, f_un)                # 2

        beta_new, _ = sp3.solve_offloading(mu, R, p, f_ecs, f_un)   # 3
        if beta_new is not None:
            beta = np.clip(np.asarray(beta_new, float), 0, 1)

        b_new, f_un_new, f_ecs_new, _ = sp4.solve_commcomp(
            W, H_rb, h_r, Psi_r, Psi_t, mu, beta, p, b)             # 4
        if b_new is not None:
            b     = np.maximum(np.asarray(b_new, float), 1e-3)
            f_un  = np.asarray(f_un_new, float)
            f_ecs = np.asarray(f_ecs_new, float)

        Psi_r, Psi_t = _update_ris(scheme, W, H_rb, h_r, Psi_r, Psi_t, b, p)    # 5

        R = compute_rates(W, H_rb, h_r, Psi_r, Psi_t, p, b)
        obj = objective(beta, mu, R, f_un, f_ecs)
        history.append(obj * 1e3)          # ms
        if verbose:
            print(f"  [{scheme}] iter {it:2d}  latency = {obj*1e3:8.3f} ms")
        if abs(prev - obj) / max(obj, 1e-12) < cfg.tol:
            break
        prev = obj

    return {"latency_ms": history[-1], "history": history}


if __name__ == "__main__":
    res = run_ao(scheme="ARO", seed=0, max_iter=20, verbose=True)
    print(f"\nFinal total e2e latency (ARO): {res['latency_ms']:.3f} ms "
          f"over {len(res['history'])} iterations")
