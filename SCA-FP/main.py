# Entry point: run the SCA-FP AO under imperfect CSI once and report.
# For the paper figures, run:  python plots.py
#
# Two comparisons in one table:
#   1. ARO / PRO / ARR  (robust design)   -- scheme ordering under CSI error
#   2. ARO robust vs ARO naive            -- the extension's core claim:
#      "naive" solves with eps=0 (pretends the estimate is exact) while the
#      true channel still carries the error; "robust" guards the margin.
# All latencies reported are scored on the TRUE channel; R_min_ok says
# whether every user's true rate met the URLLC minimum.

import warnings; warnings.filterwarnings("ignore")
import config as cfg
import ao_solver as ao


def main():
    print("=" * 62)
    print(" SCA-FP / Active STAR-RIS / DT / URLLC -- Imperfect CSI")
    print("=" * 62)
    print(f" M={cfg.M}  N={cfg.N}  J={cfg.J} (Jr={cfg.Jr}, Jt={cfg.Jt})")
    print(f" B={cfg.B/1e6:.0f} MHz  P_max={cfg.P_max} W  eps={cfg.eps}  kappa_csi={cfg.kappa_csi}")
    print("-" * 62)

    for sc in ["ARO", "PRO", "ARR"]:
        r = ao.run_ao(scheme=sc, seed=0, max_iter=20, robust=True)
        print(f" {sc} (robust): design={r['latency_ms']:8.3f} ms  "
              f"true={r['true_latency_ms']:8.3f} ms  R_min_ok={r['R_min_ok']}  "
              f"({len(r['history'])-1} iters)")

    r = ao.run_ao(scheme="ARO", seed=0, max_iter=20, robust=False)
    print(f" ARO (naive) : design={r['latency_ms']:8.3f} ms  "
          f"true={r['true_latency_ms']:8.3f} ms  R_min_ok={r['R_min_ok']}  "
          f"({len(r['history'])-1} iters)")

    print("-" * 62)
    print(" robust = solvers see the CSI-error radius eps_j   (proposed)")
    print(" naive  = solvers pretend eps_j = 0                (benchmark)")
    print(" Expected: ARO < PRO < ARR, and robust >= naive protection on R_min")


if __name__ == "__main__":
    main()
