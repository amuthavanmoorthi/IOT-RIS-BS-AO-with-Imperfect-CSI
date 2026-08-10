#flips the flag on, runs ARO across 5 κ values × 1000 seeds, resets the flag
import json, os
import numpy as np
import config as cfg
import rate
import ao_solver as ao

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scafp_result_1000seeds_hrbfix")
KAPPAS = [0.0, 0.05, 0.10, 0.15, 0.20]
SEEDS = list(range(1000))

def run():
    print(f"WORST_CASE = True  (margin_factor() forced to t=1.0)")
    print(f"scheme=ARO  robust=True  max_iter=10  kappas={KAPPAS}  seeds=0..{len(SEEDS)-1}")
    rate.WORST_CASE = True   # force t=1 for this whole sweep
    fracs = []
    for kappa in KAPPAS:
        print(f"\n--- kappa={kappa} ---")
        vals = []
        for s in SEEDS:
            r = ao.run_ao(scheme="ARO", seed=s, max_iter=10, robust=True, kappa_csi=kappa)
            vals.append(r["deadline_frac"])
            print(f"  seed={s:4d}  kappa={kappa:.2f}  "
                  f"true_latency_ms={r['true_latency_ms']:.4f}  "
                  f"deadline_frac={r['deadline_frac']:.4f}  "
                  f"R_min_frac={r['R_min_frac']:.4f}  "
                  f"running_mean={np.mean(vals)*100:.3f}%")
        fracs.append(float(np.mean(vals)))
        print(f"--- kappa={kappa} done: mean deadline_frac = {fracs[-1]*100:.2f}% ---")
    rate.WORST_CASE = False  # reset, don't leave it on for anything else

    with open(os.path.join(OUT, "figC_worstcase.json"), "w") as f:
        json.dump({"kappas": KAPPAS, "ARO-worstcase": fracs}, f, indent=1)
    print("saved figC_worstcase.json")

if __name__ == "__main__":
    run()