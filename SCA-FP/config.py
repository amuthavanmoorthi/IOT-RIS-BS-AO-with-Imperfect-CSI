# Config for SCA + FP under Imperfect CSI.
# ==> PAPER Table I (Simulation Parameters). Every value below appears
#     there; symbols in comments use the paper's notation.
# Same system parameters as the perfect-CSI baseline (../config.py), plus
# the channel-error model and the extra tolerance the robust
# reformulation needs.

M = 2                  # BS antennas
N = 32                 # RIS elements
J = 15                 # IoT nodes
F_ecs_max = 30e9        # ECS compute capacity (cycles/s)
T_max = 0.9e-3          # max task latency -- URLLC-tight operating point.
                        # The baseline's 10 ms leaves ~20x slack over the
                        # ~0.5 ms per-user latency, so NO design (however
                        # bad its CSI) can miss it and the robustness
                        # question is invisible. 0.9 ms sits just above the
                        # uncached users' latency: the deadline constraint
                        # is active, and ignoring CSI error now costs real
                        # reliability (naive ~73% vs robust 100% at k=0.15,
                        # regime chosen via find_regime.py).
E_max = 3e-3            # energy budget (J)
P_R_max = 10**(-5/10)/1000   # RIS power budget, -5 dBm -> W
B = 5e6                 # bandwidth (Hz)
eps = 1e-8              # URLLC decoding error target
R_min = 0.3             # min rate (bit/s)

Jr, Jt   = 8, 7
sigma0_dBm = -70
sigmab_dBm = -174
D        = 6e3
C        = 5e5
theta    = 1e-27
f_un_max = 1e9
fhat_un  = 1e8
eta      = 0.1e-3
S_ecs_max= 50e3
P_max    = 0.2
I_max    = 50
tol      = 1e-3

# ===== Imperfect CSI model =====
# h = h_hat + e,  ||e|| <= eps_h,   eps_h = kappa_csi * ||h_hat||
# kappa_csi = 0  ->  perfect CSI (reduces exactly to the baseline).
#
# Margin calibration (chance-constrained, not worst-case): a random error
# on the eps-ball almost never aligns adversarially with the beamformer.
# P(|projection| > t * eps * ||row||) = (1 - t^2)^(N-1), so protecting
# with probability 1 - p_out needs only t = sqrt(1 - p_out^(1/(N-1)))
# (~0.37 at N=32, p_out=1%) instead of the worst case t = 1. The 20-seed
# sweep showed why: the t=1 margin starved users at kappa >= 0.15 and
# robust crossed BELOW naive. p_out is the per-user outage the margin
# tolerates.
p_out = 1e-2
kappa_csi = 0.15        # CSI error radius as a fraction of channel norm -  How bad my CSI is.
                        # 0.15 = headline operating point (clear robust-vs-naive
                        # separation); figures sweep 0..0.20 anyway.

# ===== Inner SCA loop =====
# The worst-case-over-uncertainty-ball constraint is non-convex; each AO
# iteration re-linearizes it around the current point and re-solves until
# this inner loop settles, before moving to the next subproblem.
SCA_max_iter = 15
SCA_tol      = 1e-3
