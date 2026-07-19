# Reproduces the paper's four figures from the AO baseline.
#   Fig 2: convergence (latency vs iteration) for N = 8, 32, 64
#   Fig 3: latency vs number of RIS elements N (16..128), ARO / PRO / ARR
#   Fig 4: latency vs IoT transmit power p (19..22 dBm), ARO / PRO / ARR
#   Fig 5: grouped bars, latency vs J for S_ecs = 40 / 60 Kb
#
# The simulation data for every figure is stored as JSON in
# baseline_result/, and the PNGs are rendered FROM those files - so the
# figures can be re-styled and re-plotted without re-running anything:
#     python replot.py
#
# Absolute values depend on our assumed parameters (D, C, noise...) so they
# won't match the paper exactly; the TRENDS and ARO < PRO < ARR reproduce.

import warnings; warnings.filterwarnings("ignore")
import csv, json, os, time
import matplotlib
matplotlib.use("Agg")                       # save files, no GUI needed
import matplotlib.pyplot as plt
import numpy as np

import config as cfg
import ao_solver as ao

OUT   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_result")
ITERS = 10                                  # AO iterations per sweep run
SEEDS = list(range(5))                      # channel realizations averaged per point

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

SCHEME_STYLE = {   # line colour, MATLAB-ish yellow marker face as in the paper
    "ARO": dict(color="b", marker="o", markerfacecolor="#EDB120", markersize=6),
    "PRO": dict(color="r", marker="o", markerfacecolor="#EDB120", markersize=6),
    "ARR": dict(color="g", marker="o", markerfacecolor="#EDB120", markersize=6),
}
BAR_COLORS = {"40": "#77AC30", "60": "#D95319"}      # MATLAB green / orange


def _meta():
    return dict(date=time.strftime("%Y-%m-%d %H:%M"), ITERS=ITERS, SEEDS=SEEDS,
                M=cfg.M, J=cfg.J, Jr=cfg.Jr, Jt=cfg.Jt, B=cfg.B, D=cfg.D, C=cfg.C,
                P_max=cfg.P_max, eps=cfg.eps)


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


# ---- JSON -> CSV mirrors (same numbers, spreadsheet-friendly) ----
def export_fig2_csv():
    d = _load("fig2_convergence.json")
    hs = [d["history"][str(N)] for N in d["Ns"]]
    L = max(len(h) for h in hs)
    rows = [[i + 1] + [(h[i] if i < len(h) else "") for h in hs] for i in range(L)]
    _write_csv("fig2_convergence.csv",
               ["iteration"] + [f"N={N}" for N in d["Ns"]], rows)


def export_fig3_csv():
    d = _load("fig3_vs_N.json")
    rows = list(zip(d["Ns"], d["ARO"], d["PRO"], d["ARR"]))
    _write_csv("fig3_vs_N.csv", ["N", "ARO", "PRO", "ARR"], rows)


def export_fig4_csv():
    d = _load("fig4_vs_power.json")
    rows = list(zip(d["p_dbm"], d["ARO"], d["PRO"], d["ARR"]))
    _write_csv("fig4_vs_power.csv", ["p_dbm", "ARO", "PRO", "ARR"], rows)


def export_fig5_csv():
    d = _load("fig5_vs_J.json")
    cols = [d["data"][str(S)] for S in d["caches_kb"]]
    rows = [[J] + [c[i] for c in cols] for i, J in enumerate(d["Js"])]
    _write_csv("fig5_vs_J.csv",
               ["J"] + [f"S_ecs={S}Kb" for S in d["caches_kb"]], rows)


def export_all_csv():
    export_fig2_csv(); export_fig3_csv(); export_fig4_csv(); export_fig5_csv()


# ---- loaders: same dict shape from either format ----
def load_fig2(source="json"):
    if source == "json":
        return _load("fig2_convergence.json")
    header, rows = _read_csv("fig2_convergence.csv")
    Ns = [int(h.split("=")[1]) for h in header[1:]]
    hist = {str(N): [] for N in Ns}
    for r in rows:
        for h, v in zip(header[1:], r[1:]):
            if v != "":
                hist[h.split("=")[1]].append(float(v))
    return {"Ns": Ns, "history": hist}


def load_fig3(source="json"):
    if source == "json":
        return _load("fig3_vs_N.json")
    header, rows = _read_csv("fig3_vs_N.csv")
    cols = list(zip(*[[float(v) for v in r] for r in rows]))
    return {"Ns": [int(n) for n in cols[0]],
            "ARO": list(cols[1]), "PRO": list(cols[2]), "ARR": list(cols[3])}


def load_fig4(source="json"):
    if source == "json":
        return _load("fig4_vs_power.json")
    header, rows = _read_csv("fig4_vs_power.csv")
    cols = list(zip(*[[float(v) for v in r] for r in rows]))
    return {"p_dbm": [int(p) for p in cols[0]],
            "ARO": list(cols[1]), "PRO": list(cols[2]), "ARR": list(cols[3])}


def load_fig5(source="json"):
    if source == "json":
        return _load("fig5_vs_J.json")
    header, rows = _read_csv("fig5_vs_J.csv")
    caches = [int(h.split("=")[1].replace("Kb", "")) for h in header[1:]]
    cols = list(zip(*[[float(v) for v in r] for r in rows]))
    return {"Js": [int(j) for j in cols[0]], "caches_kb": caches,
            "data": {str(S): list(cols[i + 1]) for i, S in enumerate(caches)}}


def dbm2w(dbm):
    return 10**(dbm/10) / 1000


def set_J(J):
    cfg.J = J
    cfg.Jr = (J + 1) // 2
    cfg.Jt = J - cfg.Jr


def snapshot():
    return dict(N=cfg.N, J=cfg.J, Jr=cfg.Jr, Jt=cfg.Jt,
                P_max=cfg.P_max, S_ecs_max=cfg.S_ecs_max)


def restore(s):
    cfg.N, cfg.J, cfg.Jr, cfg.Jt = s["N"], s["J"], s["Jr"], s["Jt"]
    cfg.P_max, cfg.S_ecs_max = s["P_max"], s["S_ecs_max"]


def avg_lat(scheme):
    """Mean final latency over SEEDS channel realizations."""
    return float(np.mean([ao.run_ao(scheme=scheme, seed=s, max_iter=ITERS)["latency_ms"]
                          for s in SEEDS]))


# ================= data generation (slow, run once) =================
def build_fig2():
    s = snapshot()
    hist = {}
    for N in [8, 32, 64]:
        cfg.N = N
        hist[str(N)] = ao.run_ao(scheme="ARO", seed=0, max_iter=25)["history"]
    restore(s)
    _save("fig2_convergence.json", {"Ns": [8, 32, 64], "history": hist})


def build_fig3():
    s = snapshot()
    Ns = [16, 32, 48, 64, 80, 96, 112, 128]         # paper Fig 3 range
    res = {sc: [] for sc in ["ARO", "PRO", "ARR"]}
    for N in Ns:
        cfg.N = N
        for sc in res:
            res[sc].append(avg_lat(sc))
    restore(s)
    _save("fig3_vs_N.json", {"Ns": Ns, **res})


def build_fig4():
    s = snapshot()
    cfg.N = 32
    dbms = [19, 20, 21, 22]
    res = {sc: [] for sc in ["ARO", "PRO", "ARR"]}
    for d in dbms:
        cfg.P_max = dbm2w(d)
        for sc in res:
            res[sc].append(avg_lat(sc))
    restore(s)
    _save("fig4_vs_power.json", {"p_dbm": dbms, **res})


def build_fig5():
    s = snapshot()
    cfg.N = 32
    Js = [8, 12, 16]
    data = {}
    for S_kb in [40, 60]:                            # paper Fig 5 shows 40 / 60 Kb
        cfg.S_ecs_max = S_kb * 1e3
        ys = []
        for J in Js:
            set_J(J)
            ys.append(avg_lat("ARO"))
        data[str(S_kb)] = ys
    restore(s)
    _save("fig5_vs_J.json", {"Js": Js, "caches_kb": [40, 60], "data": data})


# ================= rendering (fast, from stored JSON) =================
def render_fig2(source="json"):
    d = load_fig2(source)
    plt.figure(figsize=(4.6, 3.6))
    for N, col in zip(d["Ns"], ["b", "r", "g"]):
        h = d["history"][str(N)]
        h = h + [h[-1]] * (25 - len(h))              # pad flat tail to 25 iters
        plt.plot(range(1, 26), h, color=col, lw=1.0, marker=".", markersize=4,
                 label=f"$N = {N}$")
    plt.xlabel("Iterations"); plt.ylabel("Total e2e latency (ms)")
    plt.xlim(1, 25); plt.xticks([5, 10, 15, 20, 25])
    plt.legend(loc="upper right")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig2_convergence.png"), dpi=200)
    plt.close(); print("rendered fig2_convergence.png")


def render_fig3(source="json"):
    d = load_fig3(source)
    plt.figure(figsize=(4.6, 3.6))
    for sc in ["ARO", "PRO", "ARR"]:
        plt.plot(d["Ns"], d[sc], lw=1.2, label=sc, **SCHEME_STYLE[sc])
    plt.xlabel("Number of RIS elements ($N$)"); plt.ylabel("Total e2e latency (ms)")
    plt.xticks(d["Ns"])
    plt.legend(loc="upper right")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig3_vs_N.png"), dpi=200)
    plt.close(); print("rendered fig3_vs_N.png")


def render_fig4(source="json"):
    d = load_fig4(source)
    plt.figure(figsize=(4.6, 3.6))
    for sc in ["ARO", "PRO", "ARR"]:
        plt.plot(d["p_dbm"], d[sc], lw=1.2, label=sc, **SCHEME_STYLE[sc])
    plt.xlabel("Transmit power (dBm)"); plt.ylabel("Total e2e latency (ms)")
    plt.xticks(d["p_dbm"])
    plt.legend(loc="upper right")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig4_vs_power.png"), dpi=200)
    plt.close(); print("rendered fig4_vs_power.png")


def render_fig5(source="json"):
    d = load_fig5(source)
    Js, x, w = d["Js"], np.arange(len(d["Js"])), 0.32
    plt.figure(figsize=(4.6, 3.6))
    for i, S_kb in enumerate(d["caches_kb"]):
        ys = d["data"][str(S_kb)]
        pos = x + (i - 0.5) * w
        plt.bar(pos, ys, w, color=BAR_COLORS[str(S_kb)],
                label=rf"$S^{{ecs}}_{{max}}$ = {S_kb}Kb")
        for xx, yy in zip(pos, ys):
            plt.text(xx, yy + 0.15, f"{yy:.4f}", ha="center", va="bottom", fontsize=8)
    plt.xlabel("Number of users ($J$)"); plt.ylabel("Total e2e latency (ms)")
    plt.xticks(x, Js)
    plt.ylim(0, max(max(v) for v in d["data"].values()) * 1.25)
    plt.legend(loc="upper left")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig5_vs_J.png"), dpi=200)
    plt.close(); print("rendered fig5_vs_J.png")


def build_all():
    build_fig2(); build_fig3(); build_fig4(); build_fig5()
    export_all_csv()                 # CSV mirrors of the JSON results


def render_all(source="json"):
    render_fig2(source); render_fig3(source); render_fig4(source); render_fig5(source)


if __name__ == "__main__":
    build_all()
    render_all()
    print("\nAll figures generated in", OUT)
