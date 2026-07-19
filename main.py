# Entry point: run the AO baseline once and report the result.
# For the full set of paper figures, run:  python plots.py

import warnings; warnings.filterwarnings("ignore")
import config as cfg
cfg.N = 32                                  # representative size (Table I min N=4 is degenerate)
import ao_solver as ao


def main():
    print("=" * 55)
    print(" Active STAR-RIS / DT / URLLC  --  AO baseline")
    print("=" * 55)
    print(f" M={cfg.M}  N={cfg.N}  J={cfg.J} (Jr={cfg.Jr}, Jt={cfg.Jt})")
    print(f" B={cfg.B/1e6:.0f} MHz  P_max={cfg.P_max} W  eps={cfg.eps}")
    print("-" * 55)

    for sc in ["ARO", "PRO", "ARR"]:
        r = ao.run_ao(scheme=sc, seed=0, max_iter=20, verbose=False)
        print(f" {sc}:  final latency = {r['latency_ms']:8.3f} ms "
              f"({len(r['history'])} iters)")

    print("-" * 55)
    print(" ARO = Active  + Optimal phase  (proposed)")
    print(" PRO = Passive + Optimal phase  (benchmark)")
    print(" ARR = Active  + Random phase   (benchmark)")
    print(" Expected ordering:  ARO < PRO < ARR")


if __name__ == "__main__":
    main()
