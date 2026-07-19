# Diagnostic: why is the SCA-FP AO loop oscillating instead of converging?
# Mirrors ao_solver.run_ao's loop body but prints per-iteration internals:
# mu (caching set), beta, min/max robust rate, and how many users had their
# signal clipped to 0 by the CSI-error margin (rate.robust_sig_lb).
#
# Delete this file once the instability is diagnosed and fixed -- it's a
# throwaway debugging tool, not part of the extension.

import warnings; warnings.filterwarnings("ignore")
import numpy as np
import config as cfg
import channels, rate, latency
import sp1_beamforming as sp1
import sp2_caching      as sp2
import sp3_offloading   as sp3
import sp4_commcomp     as sp4
import sp5_ris          as sp5
from ao_solver import compute_rates, objective, _update_ris, CSI_SEED_OFFSET

seed, scheme, max_iter = 0, "ARO", 20
kappa = cfg.kappa_csi
rng = np.random.default_rng(seed)

H_rb, h_r    = channels.gen_channels(seed=seed)
H_hat, h_hat = channels.estimate_channels(H_rb, h_r, kappa_csi=kappa, seed=seed + CSI_SEED_OFFSET)
eps = np.array([channels.uncertainty_radius(h_hat[:, j], kappa) for j in range(cfg.J)])

p     = np.full(cfg.J, cfg.P_max)
b     = np.full(cfg.J, 1.0 / cfg.J)
beta  = np.full(cfg.J, 0.5)
mu    = np.zeros(cfg.J, dtype=int)
f_un  = np.full(cfg.J, cfg.f_un_max)
f_ecs = np.full(cfg.J, cfg.F_ecs_max / cfg.J)
Psi_r = np.diag(np.exp(1j * rng.uniform(0, 2*np.pi, cfg.N)))
Psi_t = np.diag(np.exp(1j * rng.uniform(0, 2*np.pi, cfg.N)))


def clip_count(W, H_hat, h_hat, Psi_r, Psi_t, p, b, eps):
    """How many users have their signal margin >= nominal signal (clipped to 0)?"""
    n = 0
    for j in range(cfg.J):
        Psi = Psi_r if j < cfg.Jr else Psi_t
        sig_lb = rate.robust_sig_lb(W[:, j], H_hat, h_hat[:, j], Psi, eps[j])
        if sig_lb == 0.0:
            n += 1
    return n


W = sp1.solve_beamforming(H_hat, h_hat, Psi_r, Psi_t, p, eps)
Psi_r, Psi_t = _update_ris(scheme, W, H_hat, h_hat, Psi_r, Psi_t, b, p, eps)

prev = np.inf
for it in range(max_iter):
    W = sp1.solve_beamforming(H_hat, h_hat, Psi_r, Psi_t, p, eps)
    R = compute_rates(W, H_hat, h_hat, Psi_r, Psi_t, p, b, eps)

    mu_new = sp2.solve_caching(beta, R, f_ecs, f_un)
    mu_changed = np.sum(mu_new != mu)
    mu = mu_new

    beta_new, _ = sp3.solve_offloading(mu, R, p, f_ecs, f_un)
    if beta_new is not None:
        beta = np.clip(np.asarray(beta_new, float), 0, 1)

    b_new, f_un_new, f_ecs_new, sp4_status = sp4.solve_commcomp(W, H_hat, h_hat, Psi_r, Psi_t, mu, beta, p, eps, b)
    if b_new is not None:
        b, f_un, f_ecs = np.maximum(b_new, 1e-3), np.asarray(f_un_new, float), np.asarray(f_ecs_new, float)

    Psi_r, Psi_t = _update_ris(scheme, W, H_hat, h_hat, Psi_r, Psi_t, b, p, eps)

    R = compute_rates(W, H_hat, h_hat, Psi_r, Psi_t, p, b, eps)
    obj = objective(beta, mu, R, f_un, f_ecs) * 1e3
    nclip = clip_count(W, H_hat, h_hat, Psi_r, Psi_t, p, b, eps)

    print(f"it {it:2d}  lat={obj:8.3f} ms  mu_changed={mu_changed:2d}  "
          f"cached={mu.sum():2d}  R_min={R.min():.3e}  R_max={R.max():.3e}  clipped={nclip}  "
          f"sp4={sp4_status}  b_min={b.min():.4f}  b_sum={b.sum():.3f}")

    if abs(prev - obj) / max(obj, 1e-12) < cfg.tol:
        print("converged")
        break
    prev = obj
