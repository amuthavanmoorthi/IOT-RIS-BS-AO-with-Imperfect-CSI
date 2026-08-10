# Algorithm 1 (AO) under imperfect CSI.
#
# Same 5-subproblem structure as the baseline, but every subproblem now
# operates on the ESTIMATED channel (H_hat, h_hat) plus its uncertainty
# radius eps_j, instead of the true channel. The AO loop's own objective
# tracks the ROBUST (worst-case) latency -- what the design targets.
#
# After convergence we additionally score the design against the TRUE
# channel (eps=0 on H_rb/h_r -- no further margin needed, we're plugging
# in the real thing) to see what actually happens once the real channel
# realizes. That's the central question of this extension: does the
# robust design still meet the latency/rate target despite never knowing
# h_r exactly?
#
#   robust=True  -> solvers see the real eps_j (kappa_csi > 0)  [proposed]
#   robust=False -> solvers see eps_j=0 even though the true channel still
#                   has error                                   [naive
#                   baseline: what if we'd ignored the CSI error?]

import warnings
warnings.filterwarnings("ignore")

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

CSI_SEED_OFFSET = 10_000   # separate RNG stream for the estimation-error draw


def compute_rates(W, H_rb, h_r, Psi_r, Psi_t, p, b, eps):
    """PAPER Eq. (5) evaluated on the robust SNR Eq. (2)/(4)+(14).

    Per-user rate R_j (bits/s) with the given channel + eps. eps=0 gives
    the nominal rate (used to score the design on the TRUE channel).
    """
    R = np.zeros(cfg.J)
    for j in range(cfg.J):
        Psi = Psi_r if j < cfg.Jr else Psi_t
        g = rate.robust_snr(W[:, j], H_rb, h_r[:, j], Psi, p[j], b[j], eps[j])
        R[j] = rate.rate(g, b[j])
    return np.maximum(R, 1.0)


def objective(beta, mu, R, f_un=None, f_ecs=None):
    """PAPER Eq. (10a) -- total e2e latency sum_j T_j^tot (via Eq. 8)."""
    T_co = cfg.D / R
    return float(np.sum(latency.total_latency(np.asarray(beta, float),
                                              np.asarray(mu, float), T_co,
                                              f_un, f_ecs)))


def _update_ris(scheme, W, H_hat, h_hat, Psi_r, Psi_t, b, p, eps):
    if scheme == "ARR":
        return Psi_r, Psi_t
    Pr, Pt, _ = sp5.solve_ris(W, H_hat, h_hat, Psi_r, Psi_t, b, p, eps)
    if scheme == "PRO":
        Pr = np.diag(np.exp(1j * np.angle(np.diag(Pr))))
        Pt = np.diag(np.exp(1j * np.angle(np.diag(Pt))))
    return Pr, Pt


def run_ao(scheme="ARO", seed=0, max_iter=15, robust=True, kappa_csi=None, verbose=False):
    """PAPER Algorithm 1 -- Robust SCA-FP alternating optimization.

    Solves problem (10) by cycling the five subproblems until the relative
    change falls below the tolerance:
        SP1 (15)-(17)  receive beamforming, loaded MMSE
        SP2 (18)       greedy caching on robust service times
        SP3 (19)       convex offloading split
        SP4 (20)       SCA on the robust rate, joint (b, f)
        SP5 (21)-(28)  FP with closed-form per-element psi update
    t* from Eq. (13) is computed once inside rate.margin_factor() and
    threaded through SP1, SP4 and SP5.

    Run the AO loop under imperfect CSI.

    Returns:
      latency_ms       -- final ROBUST (design-time) latency
      history          -- per-iteration robust latency (ms)
      true_latency_ms  -- latency actually achieved on the TRUE channel
      R_min_ok         -- whether every user's TRUE rate met R_min
    """
    kappa = cfg.kappa_csi if kappa_csi is None else kappa_csi
    rng = np.random.default_rng(seed)

    H_rb, h_r    = channels.gen_channels(seed=seed)                          # TRUE
    H_hat, h_hat = channels.estimate_channels(H_rb, h_r, kappa_csi=kappa,
                                              seed=seed + CSI_SEED_OFFSET)    # ESTIMATE

    eps_true = np.array([channels.uncertainty_radius(h_hat[:, j], kappa)
                        for j in range(cfg.J)])
    eps = eps_true if robust else np.zeros(cfg.J)   # what the solvers actually see

    p     = np.full(cfg.J, cfg.P_max)
    b     = np.full(cfg.J, 1.0 / cfg.J)
    beta  = np.full(cfg.J, 0.5)
    mu    = np.zeros(cfg.J, dtype=int)
    f_un  = np.full(cfg.J, cfg.f_un_max)
    f_ecs = np.full(cfg.J, cfg.F_ecs_max / cfg.J)
    Psi_r = np.diag(np.exp(1j * rng.uniform(0, 2*np.pi, cfg.N)))
    Psi_t = np.diag(np.exp(1j * rng.uniform(0, 2*np.pi, cfg.N)))

    W = sp1.solve_beamforming(H_hat, h_hat, Psi_r, Psi_t, p, eps)
    R0 = compute_rates(W, H_hat, h_hat, Psi_r, Psi_t, p, b, eps)
    history = [objective(beta, mu, R0, f_un, f_ecs) * 1e3]
    Psi_r, Psi_t = _update_ris(scheme, W, H_hat, h_hat, Psi_r, Psi_t, b, p, eps)

    # AO with discrete caching + SCA re-linearization isn't guaranteed
    # monotone, so keep the best iterate seen and report/score THAT --
    # a transient wobble then can't corrupt the returned design.
    best = {"obj": history[0] / 1e3, "W": W.copy(), "Psi_r": Psi_r.copy(),
            "Psi_t": Psi_t.copy(), "b": b.copy(), "beta": beta.copy(),
            "mu": mu.copy(), "f_un": f_un.copy(), "f_ecs": f_ecs.copy()}
    prev = np.inf
    for it in range(max_iter):
        W = sp1.solve_beamforming(H_hat, h_hat, Psi_r, Psi_t, p, eps)         # 1
        R = compute_rates(W, H_hat, h_hat, Psi_r, Psi_t, p, b, eps)

        mu = sp2.solve_caching(beta, R, f_ecs, f_un)                         # 2

        beta_new, _ = sp3.solve_offloading(mu, R, p, f_ecs, f_un)            # 3
        if beta_new is not None:
            beta = np.clip(np.asarray(beta_new, float), 0, 1)

        b_new, f_un_new, f_ecs_new, _ = sp4.solve_commcomp(
            W, H_hat, h_hat, Psi_r, Psi_t, mu, beta, p, eps, b)              # 4
        if b_new is not None:
            b     = np.maximum(np.asarray(b_new, float), 1e-3)
            f_un  = np.asarray(f_un_new, float)
            f_ecs = np.asarray(f_ecs_new, float)

        Psi_r, Psi_t = _update_ris(scheme, W, H_hat, h_hat, Psi_r, Psi_t, b, p, eps)  # 5

        R = compute_rates(W, H_hat, h_hat, Psi_r, Psi_t, p, b, eps)
        obj = objective(beta, mu, R, f_un, f_ecs)
        history.append(obj * 1e3)
        if obj < best["obj"]:
            best = {"obj": obj, "W": W.copy(), "Psi_r": Psi_r.copy(),
                    "Psi_t": Psi_t.copy(), "b": b.copy(), "beta": beta.copy(),
                    "mu": mu.copy(), "f_un": f_un.copy(), "f_ecs": f_ecs.copy()}
        if verbose:
            print(f"  [{scheme}] iter {it:2d}  robust latency = {obj*1e3:8.3f} ms")
        if abs(prev - obj) / max(obj, 1e-12) < cfg.tol:
            break
        prev = obj

    # score the BEST design (not the last iterate) against the TRUE channel
    R_true   = compute_rates(best["W"], H_rb, h_r, best["Psi_r"], best["Psi_t"],
                             p, best["b"], np.zeros(cfg.J))
    true_obj = objective(best["beta"], best["mu"], R_true,
                         best["f_un"], best["f_ecs"])
    T_true = latency.total_latency(np.asarray(best["beta"], float),
                                   np.asarray(best["mu"], float),
                                   cfg.D / R_true, best["f_un"], best["f_ecs"])

    return {
        "latency_ms": best["obj"] * 1e3,
        "history": history,
        "true_latency_ms": true_obj * 1e3,
        "R_min_ok": bool(np.all(R_true >= cfg.R_min)),
        "R_min_frac": float(np.mean(R_true >= cfg.R_min)),
        # URLLC reliability: fraction of users whose TRUE latency meets the
        # deadline. (R_min=0.3 bit/s from Table I is trivially met by
        # everyone -- even a starved user at the 1 bit/s floor -- so the
        # deadline, not the rate, is the metric that can actually fail.)
        "deadline_frac": float(np.mean(T_true <= cfg.T_max)),
    }


if __name__ == "__main__":
    res = run_ao(scheme="ARO", seed=0, max_iter=20, robust=True, verbose=True)
    print(f"\nRobust (design) latency:  {res['latency_ms']:.3f} ms")
    print(f"True (achieved) latency:  {res['true_latency_ms']:.3f} ms")
    print(f"All users met R_min?     {res['R_min_ok']}")
