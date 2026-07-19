M = 2                  # BS antennas
N = 4                  # RIS elements (sweep 16,32,48,64,... for Fig 3)
J = 15                 # IoT nodes - 15 IoT devices (sensors/nodes) sending tasks
F_ecs_max = 30e9       # ECS compute capacity, 30 GHz (cycles/s) - 
T_max = 10e-3          # max task latency, 10 

E_max = 3e-3           # energy budget, 3 mJ - max energy one IoT device may spend (computing + transmitting) per task. 
# mJ = milliJoule = 1/1000 of a Joule. Joule = unit of energy. So 3 mJ = a tiny amount of energy per task

P_R_max = 10**(-5/10)/1000   # RIS power budget, -5 dBm → Watts
#  the IoT device's signal is very weak by the time it reaches the RIS. 
#  Passive RIS just bounces it (stays weak). 
#  Active RIS has mini power-amplifiers that make the signal louder/stronger before sending it to the BS — like a megaphone.
# But a megaphone needs electricity. "How much juice" = how much electrical power those amplifiers are allowed to draw.
#  P_R_max caps it. More power = louder signal, but you can't exceed the cap.

B = 5e6                # bandwidth, 5 MHz - wireless channel bandwidth, IoT device → RIS → BS (the uplink radio link)
eps = 1e-8             # URLLC decoding error (ε_k) - 1 error in 100 million
R_min = 0.3            # min rate, 0.3 bit/s (as printed in paper) = minimum data rate each device must get, or its URLLC deadline fails

#assumed  (not in Table 1)
# Table I lists only 9 values. Eqs 2-11 need more; the paper used these
# but never printed them. Values below are reasonable guesses (suspects
# if results don't match the paper).

Jr, Jt   = 8, 7        # reflection/transmission user split, Jr+Jt=J
sigma0_dBm = -70       # RIS dynamic noise sigma0^2 (active-RIS noise)
sigmab_dBm = -174       # BS AWGN sigma_b^2 / N0
D        = 6e3         # task data size D_j (bits). Calibrated so results land in the
                       # paper's plotted ranges (Fig 2: 10-25 ms, Fig 3: 8-10 ms) and so
                       # S_ecs=40..60 Kb caches 6..10 of 15 tasks (Fig 5 sensitivity).
C        = 5e5         # required CPU cycles C_j (calibrated with D, see above)
theta    = 1e-27       # compute energy coefficient theta
f_un_max = 1e9         # local processing rate cap (1 GHz)
fhat_un  = 1e8         # DT processing-rate estimation error fhat (Eq 6/7)
eta      = 0.1e-3      # transmission time interval (TTI)
S_ecs_max= 50e3        # caching capacity (sweep 40e3..60e3 for Fig 5)
P_max    = 0.2   # per-IoT tx power cap P_j^max, 0.2 W ~ 23 dBm (Fig 4 sweeps p over 19-22 dBm; the -5 dBm in Table I is the RIS budget P_R_max, not this)
I_max    = 50          # AO iterations
tol      = 1e-3        # convergence tolerance

# ===== Equations using these params (transcribed from paper, Eq 2-11) =====
#
# SNR reflection (Eq 2),  j in Jr:
#   gamma_j = |w_j^H h_j|^2 * p_j
#             / ( ||w_j^H H_rb Psi_r||^2 * sigma0^2 + ||w_j^H||^2 * B*b_j*N0 )
#
# SNR transmission (Eq 4), j in Jt:
#   gamma_j = |w_j^H h_j|^2 * p_j
#             / ( ||w_j^H H_rb Psi_t||^2 * sigma0^2 + ||w_j^H||^2 * B*b_j*N0 )
#
# Finite-blocklength rate (Eq 5):
#   R_j = (B/ln2) * [ b_j*ln(1+gamma_j) - sqrt(b_j*V_j/(eta*B)) * Qinv(eps) ]
#   V_j = 1 - (1+gamma_j)^(-2)            # channel dispersion
#   T_co_j = D_j / R_j                    # uplink tx latency (text after Eq 5)
#
# DT processing latency (Eq 6), P in {un,ecs}:
#   T_P_j = zeta_j*C_j / f_ek_P ,  f_ek_P = f_P - fhat_P
#   zeta_j = beta_j (local) ,  zeta_j = 1-beta_j (offloaded)
#
# Computation energy (Eq 7):   E_cp_j = beta_j*theta*C_j*(f_un - fhat_un)^2 / 2
# Communication energy (Eq 8): E_cm_j = (1-beta_j)*p_j*D_j / R_j
# Total energy (Eq 9):         E_tot_j = (1-mu_j)*(E_cp_j + E_cm_j)
#
# Total latency (Eq 10):
#   T_tot_j = mu_j*C_j/f_ek_ecs + (1-mu_j)*( T_un_j + T_co_j + T_ecs_j )
#
# Constraints (Eq 11): T_tot<=T_max(11b), F_ecs_max(11c), E_tot<=E_max(11d),
#   R_j>=R_min(11e), sum b_j<=1(11f), sum mu_j*D_j<=S_ecs_max(11g),
#   power<=P_R_max(11j)

