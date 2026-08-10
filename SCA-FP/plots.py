# Figures for the SCA-FP / Imperfect-CSI extension.
#   fig A: convergence of the robust AO for kappa = 0 / 0.05 / 0.10
#   fig B: TRUE achieved latency vs kappa -- ARO robust vs ARO naive
#          (+ PRO/ARR robust for scheme context)
#   fig C: URLLC reliability vs kappa -- fraction of users whose TRUE
#          latency met the T_max deadline, robust vs naive
#   fig D: deadline reliability vs number of users J (grouped bars) at
#          fixed kappa = 0.15, robust vs naive. Latency vs J shows no
#          story (CSI damage appears as deadline misses, not average
#          latency), so the bars show reliability; latency is kept in
#          the JSON/CSV for reference.
#
# Same storage discipline as the baseline: simulation data saved as
# JSON + CSV in scafp_result/, PNGs rendered FROM the stored files, so
#     python replot.py [json|csv]
# re-styles without re-running anything.

import warnings; warnings.filterwarnings("ignore")
import csv, json, os, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as cfg
import ao_solver as ao

OUT     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scafp_result_1000seeds_hrbfix")
                # NEW folder: results after the H_rb consistency fix in
                # channels.py (estimate no longer corrupts the RIS-BS link).
                # The pre-fix data stays archived in scafp_result_1000seeds/.
PNG_DIR = OUT   # where rendered PNGs go; replot.py can point this elsewhere
                # to try a new style without touching existing figures
ITERS  = 10                                 # AO iterations per sweep run
SEEDS  = list(range(1000))                  # channel realizations per point
                                            # (FINAL submission run; drop to
                                            #  20 for a quick preview)
KAPPAS = [0.0, 0.05, 0.10, 0.15, 0.20]      # CSI error levels swept in figs B/C

# ---------------- paper (MATLAB-like) style ----------------
plt.rcParams.update({
    "font.family":      "serif",
    "mathtext.fontset": "cm",
    "font.size":        11,
    "axes.linewidth":   0.8,
    "xtick.direction":  "in",
    "ytick.direction":  "in",
    "xtick.top":        True,
    "ytick.right":      True,
    "legend.fancybox":  False,
    "legend.edgecolor": "black",
    "legend.framealpha": 1.0,
    "axes.grid":      True,
    "grid.color":     "0.85",
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
})

# line style differs per scheme in addition to colour, so the figures
# survive grayscale printing (style adopted from Makin et al., OJ-COMS'26)
STYLE = {
    "ARO-robust":    dict(color="b", linestyle="-",  marker="o", markerfacecolor="#EDB120", markersize=6),
    "ARO-naive":     dict(color="k", linestyle="--", marker="s", markerfacecolor="w",       markersize=6),
    "PRO-robust":    dict(color="r", linestyle="-.", marker="o", markerfacecolor="#EDB120", markersize=6),
    "ARR-robust":    dict(color="g", linestyle=":",  marker="^", markerfacecolor="#EDB120", markersize=6),
    "ARO-worstcase": dict(color="m", linestyle="-.", marker="d", markerfacecolor="w",       markersize=6),
}

NAMES = {
    "ARO-robust":    "Proposed",
    "ARO-naive":     "Non-robust",
    "PRO-robust":    "PRO",
    "ARR-robust":    "ARR",
    "ARO-worstcase": "Worst-case ($t=1$)",
}


def _meta():
    return dict(date=time.strftime("%Y-%m-%d %H:%M"), ITERS=ITERS, SEEDS=SEEDS,
                M=cfg.M, N=cfg.N, J=cfg.J, Jr=cfg.Jr, Jt=cfg.Jt, B=cfg.B,
                D=cfg.D, C=cfg.C, P_max=cfg.P_max, eps=cfg.eps)


def _save(name, data):
    os.makedirs(OUT, exist_ok=True)
    data["meta"] = _meta()
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(data, f, indent=1)
    print("saved", name)


def _load(name):
    with open(os.path.join(OUT, name)) as f:
        return json.load(f)


def _write_csv(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("saved", name)


def _read_csv(name):
    with open(os.path.join(OUT, name), newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


# ================= data generation (slow, run once) =================
def build_figA():
    # convergence across N (kappa fixed at the headline operating point):
    # curves for different kappa overlap into a single line -- kappa barely
    # moves the DESIGN latency (that story is fig B/C) -- while different N
    # separate vertically and show "converges in 2-3 iters regardless of N"
    Ns, hist = [16, 32, 64], {}
    snapN = cfg.N
    for N in Ns:
        cfg.N = N
        r = ao.run_ao(scheme="ARO", seed=0, max_iter=25, robust=True)
        hist[str(N)] = r["history"]
    cfg.N = snapN
    _save("figA_convergence.json", {"Ns": Ns, "kappa": cfg.kappa_csi, "history": hist})


def _sweep_point(scheme, robust, kappa):
    """MEDIAN true latency and mean deadline-met fraction over SEEDS.

    Median, not mean: at high kappa the worst-case margin can swallow a
    user's whole signal (robust SNR -> 0), the design then starves that
    user and its true rate hits the 1 bit/s floor -> latency ~ 6e6 ms.
    One such seed would wreck a mean; the collapse itself is reported
    where it belongs -- fig C's reliability curve."""
    lats, fracs = [], []
    for s in SEEDS:
        r = ao.run_ao(scheme=scheme, seed=s, max_iter=ITERS,
                      robust=robust, kappa_csi=kappa)
        lats.append(r["true_latency_ms"])
        fracs.append(r["deadline_frac"])
    return float(np.median(lats)), float(np.mean(fracs))


def build_figBC():
    """One sweep feeds both figures (latency AND reliability per run)."""
    configs = {"ARO-robust": ("ARO", True), "ARO-naive": ("ARO", False),
               "PRO-robust": ("PRO", True), "ARR-robust": ("ARR", True)}
    lat  = {k: [] for k in configs}
    frac = {k: [] for k in configs}
    for kappa in KAPPAS:
        for key, (sc, rb) in configs.items():
            L, F = _sweep_point(sc, rb, kappa)
            lat[key].append(L)
            frac[key].append(F)
        print(f"  kappa={kappa} done")
    _save("figB_vs_kappa.json", {"kappas": KAPPAS, **lat})
    _save("figC_rmin_vs_kappa.json", {"kappas": KAPPAS,
                                      "ARO-robust": frac["ARO-robust"],
                                      "ARO-naive":  frac["ARO-naive"]})


def set_J(J):
    cfg.J = J
    cfg.Jr = (J + 1) // 2
    cfg.Jt = J - cfg.Jr


def build_figD():
    # J = 14..18 maps the load transition: below it everyone meets the
    # deadline (cache + slack absorb the CSI error), above it (J=20) the
    # deadline is infeasible for ALL transmitting users in both designs
    # (reliability collapses to the cached fraction 8/J for both)
    KAPPA_D, Js = 0.15, [14, 15, 16, 17]   # 18 = same wall as 17, redundant
    snap = (cfg.J, cfg.Jr, cfg.Jt)
    lat  = {"robust": [], "naive": []}
    frac = {"robust": [], "naive": []}
    for J in Js:
        set_J(J)
        for key, rb in (("robust", True), ("naive", False)):
            L, F = _sweep_point("ARO", rb, KAPPA_D)
            lat[key].append(L)
            frac[key].append(F)
    cfg.J, cfg.Jr, cfg.Jt = snap
    _save("figD_vs_J.json", {"Js": Js, "kappa": KAPPA_D,
                             "frac_robust": frac["robust"], "frac_naive": frac["naive"],
                             "lat_robust":  lat["robust"],  "lat_naive":  lat["naive"]})


# ---- JSON -> CSV mirrors ----
def export_all_csv():
    d = _load("figA_convergence.json")
    hs = [d["history"][str(N)] for N in d["Ns"]]
    L = max(len(h) for h in hs)
    rows = [[i + 1] + [(h[i] if i < len(h) else "") for h in hs] for i in range(L)]
    _write_csv("figA_convergence.csv",
               ["iteration"] + [f"N={N}" for N in d["Ns"]], rows)

    d = _load("figB_vs_kappa.json")
    keys = ["ARO-robust", "ARO-naive", "PRO-robust", "ARR-robust"]
    rows = [[k] + [d[key][i] for key in keys] for i, k in enumerate(d["kappas"])]
    _write_csv("figB_vs_kappa.csv", ["kappa"] + keys, rows)

    d = _load("figC_rmin_vs_kappa.json")
    rows = [[k, d["ARO-robust"][i], d["ARO-naive"][i]]
            for i, k in enumerate(d["kappas"])]
    _write_csv("figC_rmin_vs_kappa.csv", ["kappa", "ARO-robust", "ARO-naive"], rows)

    d = _load("figD_vs_J.json")
    rows = [[J, d["frac_robust"][i], d["frac_naive"][i],
             d["lat_robust"][i], d["lat_naive"][i]] for i, J in enumerate(d["Js"])]
    _write_csv("figD_vs_J.csv",
               ["J", "frac_robust", "frac_naive", "lat_robust", "lat_naive"], rows)


# ---- loaders: same dict shape from either format ----
def load_figA(source="json"):
    if source == "json":
        return _load("figA_convergence.json")
    header, rows = _read_csv("figA_convergence.csv")
    Ns = [int(h.split("=")[1]) for h in header[1:]]
    hist = {str(N): [] for N in Ns}
    for r in rows:
        for h, v in zip(header[1:], r[1:]):
            if v != "":
                hist[h.split("=")[1]].append(float(v))
    return {"Ns": Ns, "history": hist}


def load_figB(source="json"):
    if source == "json":
        return _load("figB_vs_kappa.json")
    header, rows = _read_csv("figB_vs_kappa.csv")
    cols = list(zip(*[[float(v) for v in r] for r in rows]))
    out = {"kappas": list(cols[0])}
    for i, key in enumerate(header[1:]):
        out[key] = list(cols[i + 1])
    return out


def load_figC(source="json"):
    if source == "json":
        d = _load("figC_rmin_vs_kappa.json")
    else:
        header, rows = _read_csv("figC_rmin_vs_kappa.csv")
        cols = list(zip(*[[float(v) for v in r] for r in rows]))
        d = {"kappas": list(cols[0]),
             "ARO-robust": list(cols[1]), "ARO-naive": list(cols[2])}
    # worst-case (t=1) sweep is a separate, later file -- merge in if present
    wc_path = os.path.join(OUT, "figC_worstcase.json")
    if os.path.exists(wc_path):
        with open(wc_path) as f:
            wc = json.load(f)
        d["ARO-worstcase"] = wc["ARO-worstcase"]
    return d


def load_figD(source="json"):
    if source == "json":
        return _load("figD_vs_J.json")
    header, rows = _read_csv("figD_vs_J.csv")
    cols = list(zip(*[[float(v) for v in r] for r in rows]))
    return {"Js": [int(j) for j in cols[0]], "kappa": 0.15,
            "frac_robust": list(cols[1]), "frac_naive": list(cols[2]),
            "lat_robust":  list(cols[3]), "lat_naive":  list(cols[4])}


# ================= rendering (fast, from stored data) =================
def render_figA(source="json"):
    d = load_figA(source)
    plt.figure(figsize=(4.6, 3.6))
    for N, col in zip(d["Ns"], ["b", "r", "g"]):
        h = d["history"][str(N)]
        h = h + [h[-1]] * (25 - len(h))
        plt.plot(range(1, 26), h, color=col, lw=1.0, marker=".", markersize=4,
                 label=rf"$N = {N}$")
    plt.xlabel("Iterations"); plt.ylabel("Total e2e latency (ms)")
    plt.yscale("log")   # random init can be arbitrarily bad (rate-floor
                        # blowup); log axis shows the 1e6 -> 8 ms recovery
    plt.xlim(1, 25); plt.xticks([5, 10, 15, 20, 25])
    plt.margins(x=0)
    plt.legend(loc="upper right")
    plt.tight_layout(); plt.savefig(os.path.join(PNG_DIR, "figA_convergence.png"), dpi=200)
    plt.close(); print("rendered figA_convergence.png")


def render_figB(source="json"):
    d = load_figB(source)
    plt.figure(figsize=(4.6, 3.6))
    for key in ["ARO-robust", "ARO-naive", "PRO-robust", "ARR-robust"]:
        plt.plot(d["kappas"], d[key], lw=1.2, label=NAMES[key], **STYLE[key])
    plt.xlabel(r"CSI error level ($\kappa$)")
    plt.ylabel("True e2e latency (ms)")
    plt.xticks(d["kappas"], [("0" if k == 0 else f"{k:.2f}") for k in d["kappas"]])
    plt.margins(x=0)
    plt.legend(loc="center left")
    # operating-point callout (boxed, Makin et al. style)
    plt.text(0.62, 0.55, rf"$N = {cfg.N}$, $T_{{max}} = {cfg.T_max*1e3:.1f}$ ms",
             transform=plt.gca().transAxes, fontsize=9,
             bbox=dict(boxstyle="square,pad=0.35", fc="w", ec="k", lw=0.8))
    plt.tight_layout(); plt.savefig(os.path.join(PNG_DIR, "figB_vs_kappa.png"), dpi=200)
    plt.close(); print("rendered figB_vs_kappa.png")


def render_figC(source="json"): #merges that JSON and draws the third curve
    d = load_figC(source)
    keys = ["ARO-robust", "ARO-naive"] + (["ARO-worstcase"] if "ARO-worstcase" in d else [])
    plt.figure(figsize=(4.6, 3.6))
    for key in keys:
        plt.plot(d["kappas"], [100 * v for v in d[key]], lw=1.2,
                 label=NAMES[key], **STYLE[key])
    plt.xlabel(r"CSI error level ($\kappa$)")
    plt.ylabel(r"Users meeting $T_{max}$ deadline (%)")
    plt.xticks(d["kappas"], [("0" if k == 0 else f"{k:.2f}") for k in d["kappas"]])
    y_lo = 60 if "ARO-worstcase" in d else 80   # worst-case dips to ~69%
    plt.ylim(y_lo, 102); plt.yticks(range(y_lo, 101, 10))
    plt.margins(x=0)
    # shaded reliability-violation band (Makin et al. "Unfeasible region" style)
    # threshold = the paper's own chance-constraint target (1 - p_out), NOT an
    # arbitrary plotting choice -- so the figure matches Sec. III's formal
    # guarantee instead of an unrelated cosmetic number.
    REL_TARGET = (1 - cfg.p_out) * 100
    plt.axhspan(80, REL_TARGET, color="#F2D8B2", alpha=0.55, zorder=0)
    plt.text(0.35, 0.30, "URLLC violation", transform=plt.gca().transAxes,
             fontsize=9, color="#7A5C2E")
    plt.legend(loc="lower left")
    plt.tight_layout(); plt.savefig(os.path.join(PNG_DIR, "figC_rmin_vs_kappa.png"), dpi=200)
    plt.close(); print("rendered figC_rmin_vs_kappa.png")


def render_figD(source="json"):
    d = load_figD(source)
    x, w = np.arange(len(d["Js"])), 0.32
    plt.figure(figsize=(5.2, 3.6))
    for i, (key, col, name) in enumerate((("frac_robust", "#77AC30", "Proposed"),
                                          ("frac_naive",  "#D95319", "Non-robust"))):
        ys = [100 * v for v in d[key]]
        pos = x + (i - 0.5) * w
        plt.bar(pos, ys, w, color=col, label=name)
        for xx, yy in zip(pos, ys):
            lab = f"{yy:.1f}".removesuffix(".0")   # "100.0" -> "100"
            plt.text(xx, yy + 1.5, lab, ha="center", va="bottom", fontsize=7)
    plt.xlabel("Number of users ($J$)")
    plt.ylabel(r"Users meeting $T_{max}$ deadline (%)")
    plt.xticks(x, d["Js"])
    plt.ylim(0, 132); plt.yticks([0, 20, 40, 60, 80, 100])
    plt.legend(loc="upper center", ncol=2)
    plt.tight_layout(); plt.savefig(os.path.join(PNG_DIR, "figD_vs_J.png"), dpi=200)
    plt.close(); print("rendered figD_vs_J.png")


def build_all():
    build_figA()
    build_figBC()
    build_figD()
    export_all_csv()


def render_all(source="json"):
    os.makedirs(PNG_DIR, exist_ok=True)
    render_figA(source); render_figB(source); render_figC(source); render_figD(source)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:          # e.g.  python plots.py 20  -> quick preview
        n = int(sys.argv[1])       # into its own folder; the final-run data
        SEEDS = list(range(n))     # in OUT is never touched by a preview
        OUT = PNG_DIR = OUT + f"_preview{n}"
    build_all()
    render_all()
    print("\nAll figures generated in", OUT)
