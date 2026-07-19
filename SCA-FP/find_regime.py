# Regime finder: where does ignoring CSI error actually hurt?
#
# The robust-vs-naive gap is ~1% at the baseline operating point because
# the system has huge slack: 8 of 15 users are cached (no uplink at all),
# the deadline (10 ms) is ~20x the typical latency, and N=32 gives SNR
# headroom. This script stress-tests candidate regimes -- less caching,
# tighter deadline, fewer RIS elements, lower power, more users, higher
# kappa -- and prints the latency gap % and deadline-reliability gap for
# each, so the paper's operating regime is chosen from data.
#
# Throwaway analysis tool (like diagnose_ao.py): delete after the regime
# is chosen and baked into plots.py.

import warnings; warnings.filterwarnings("ignore")
import numpy as np
import config as cfg
import ao_solver as ao

SEEDS = range(3)          # quick scan; final figures use more


def set_J(J):
    cfg.J = J
    cfg.Jr = (J + 1) // 2
    cfg.Jt = J - cfg.Jr


def snapshot():
    return dict(N=cfg.N, J=cfg.J, Jr=cfg.Jr, Jt=cfg.Jt, P_max=cfg.P_max,
                S_ecs_max=cfg.S_ecs_max, T_max=cfg.T_max)


def restore(s):
    cfg.N, cfg.J, cfg.Jr, cfg.Jt = s["N"], s["J"], s["Jr"], s["Jt"]
    cfg.P_max, cfg.S_ecs_max, cfg.T_max = s["P_max"], s["S_ecs_max"], s["T_max"]


def score(kappa, robust):
    lats, fracs = [], []
    for s in SEEDS:
        r = ao.run_ao(scheme="ARO", seed=s, max_iter=10,
                      robust=robust, kappa_csi=kappa)
        lats.append(r["true_latency_ms"])
        fracs.append(r["deadline_frac"])
    return float(np.median(lats)), float(np.mean(fracs))


# Round 2. Round 1 (caching/N/J variations at 10-3 ms deadlines) showed
# gap <= 2%, reliability 100% everywhere. Physics: (a) rate = ln(1+gamma)
# compresses a 30% SNR error to ~3% rate error at the high SNR the active
# RIS maintains; (b) per-user latency (~0.5-1.5 ms) never approached the
# deadline. Round 2 therefore: no caching (everyone transmits), LOW power
# (low SNR -> log no longer compresses), and deadlines set just above the
# actual per-user latency so naive's optimism can actually miss them.
#
# Round 3. Round 2 found the separation: deadline near the per-user
# latency -> "noC T=1.7ms" gave robust 100% vs naive 64% reliability.
# But S_ecs=0 amputates the caching subsystem (reviewer bait). Round 3
# checks whether the same separation appears with caching INTACT and the
# deadline near the UNCACHED users' latency (~0.9-1.1 ms at S=50Kb).
#
# name -> (config changes, kappa)
REGIMES = {
    "cache (ref, k=.15)":        ({},                                0.15),
    "cache T=0.9ms":             ({"T_max": 0.9e-3},                 0.15),
    "cache T=1.0ms":             ({"T_max": 1.0e-3},                 0.15),
    "cache T=1.1ms":             ({"T_max": 1.1e-3},                 0.15),
    "cache T=1.0ms k=.10":       ({"T_max": 1.0e-3},                 0.10),
    "cache T=1.0ms k=.20":       ({"T_max": 1.0e-3},                 0.20),
    "cache T=1.0ms P=.1":        ({"T_max": 1.0e-3, "P_max": 0.1},   0.15),
    "noC T=1.7ms (round2 ref)":  ({"S_ecs_max": 0, "T_max": 1.7e-3}, 0.15),
}

if __name__ == "__main__":
    print(f"{'regime':26s} {'robust ms':>10s} {'naive ms':>10s} {'gap %':>7s} "
          f"{'rob dl%':>8s} {'nai dl%':>8s} {'ms/user':>8s} {'T_max':>7s}")
    print("-" * 88)
    for name, (changes, kappa) in REGIMES.items():
        s = snapshot()
        if "J" in changes:
            set_J(changes.pop("J"))
        for k, v in changes.items():
            setattr(cfg, k, v)
        lr, fr = score(kappa, robust=True)
        ln, fn = score(kappa, robust=False)
        gap = 100 * (ln - lr) / lr if lr > 0 else float("nan")
        print(f"{name:26s} {lr:10.3f} {ln:10.3f} {gap:6.1f}% "
              f"{100*fr:7.1f}% {100*fn:7.1f}% {lr/cfg.J:8.3f} {cfg.T_max*1e3:5.1f}ms")
        restore(s)
