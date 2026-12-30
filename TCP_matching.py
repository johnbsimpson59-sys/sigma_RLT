"""
TCP Calculation: EBRT and RLT with σ_RLT MSE Matching
======================================================
This script calculates tumour control probability (TCP) distributions for:
  1. External Beam Radiotherapy (EBRT) — incorporating geometric and dosimetric
     uncertainties via Monte Carlo simulation
  2. Radioligand Therapy (RLT) — incorporating dose delivery uncertainty
     described by a single Gaussian parameter σ_RLT

It then finds the σ_RLT that best matches the EBRT TCP population distribution
via minimisation of the Mean Squared Error (MSE) between the two sorted
(quantile-matched) TCP distributions.

Model summary
-------------
EBRT TCP:
  - Lesion position drawn from mixture PDF:
      58% abutting capsule (d=0), 42% TruncExp(λ=2.5mm, d_max=10mm)
  - Geometric shift: |N(0, σ_geo²)|   [half-normal]
  - Dose fraction:    N(1, σ_dose²)   [normal, clamped ≥ 0]
  - Dose penumbra beyond PTV boundary: fitted biexponential
      D(r) = D_presc × 0.956 × [0.957·exp(-r'/4.63) + 0.043·exp(-r'/100)]
      where r' = max(r−2, 0) mm from PTV boundary
  - LQ cell survival: S = exp[-n·(α·d + β·d²)]
  - TCP = exp(-Σ_voxels N_vox·S_vox)   [Poisson]

RLT TCP:
  - Dose drawn from N(D_presc, (σ_RLT/100 × D_presc)²)
  - No geometric uncertainty (uniform tumour dose)
  - TCP = exp(-ρ·V·S)

σ_RLT matching:
  - Sort both TCP vectors independently (quantile-to-quantile)
  - Minimise MSE between sorted vectors over σ_RLT ∈ [0%, 60%]
  - Brent's bounded scalar method, convergence 0.05 pp

Radiobiology parameters
-----------------------
  α = 0.15 Gy⁻¹,  β = 0.10 Gy⁻²,  α/β = 1.5 Gy
  n = 5 fractions
  ρ = 10⁷ cells/cc  (clonogen density)

References
----------
  Nahum & Sanchez-Nieto, Phys Med Biol (2001)
  Bentzen & Ritter, Radiother Oncol (2005)
  Hänscheid et al., J Nucl Med (2018)
  van Herk et al., Int J Radiat Oncol Biol Phys (2000)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize_scalar
from scipy.stats import truncexpon

# #############################################################################
# ██╗   ██╗ █████╗ ██████╗ ██╗ █████╗ ██████╗ ██╗     ███████╗███████╗
# ██║   ██║██╔══██╗██╔══██╗██║██╔══██╗██╔══██╗██║     ██╔════╝██╔════╝
# ██║   ██║███████║██████╔╝██║███████║██████╔╝██║     █████╗  ███████╗
# ╚██╗ ██╔╝██╔══██║██╔══██╗██║██╔══██║██╔══██╗██║     ██╔══╝  ╚════██║
#  ╚████╔╝ ██║  ██║██║  ██║██║██║  ██║██████╔╝███████╗███████╗███████║
#   ╚═══╝  ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝╚═╝  ╚═╝╚═════╝ ╚══════╝╚══════╝╚══════╝
#
#  >>>>  ALL USER-ADJUSTABLE VARIABLES ARE IN THIS SECTION  <<<<
#  >>>>  DO NOT CHANGE ANYTHING BELOW THE CLOSING MARKER    <<<<
#
# #############################################################################

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — RADIOBIOLOGY
# ─────────────────────────────────────────────────────────────────────────────
ALPHA   = 0.15      # [Gy⁻¹]   LQ alpha parameter
BETA    = 0.10      # [Gy⁻²]   LQ beta parameter
N_FRAC  = 5         # [-]       number of fractions
D_PRESC = 7.25      # [Gy/fx]   dose per fraction → total = D_PRESC × N_FRAC (36.25 Gy)
RHO     = 1e7       # [/cc]     clonogen density

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — TUMOUR GEOMETRY
# ─────────────────────────────────────────────────────────────────────────────
V_CC    = 1.0       # [cc]      lesion volume (sphere radius derived automatically)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — LESION POSITION DISTRIBUTION (mixture PDF)
# ─────────────────────────────────────────────────────────────────────────────
P_ABUT  = 0.58      # [-]       probability of lesion abutting capsule (d=0)
LAM     = 2.5       # [mm]      TruncExp decay constant (mean of non-truncated)
D_MAX   = 10.0      # [mm]      maximum capsule-to-lesion distance (truncation)
PTV     = 3.0       # [mm]      PTV expansion margin beyond capsule

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — EBRT UNCERTAINTY BUDGETS
# Each value is a 1-SD uncertainty (mm for geometric, % for dosimetric).
# Combined σ is computed as quadrature sum of individual sources.
# ─────────────────────────────────────────────────────────────────────────────

# Best-practice (BP)
GEO_BP = dict(
    delineation   = 2.0,   # [mm]  target delineation (CTV)
    setup_sys     = 1.0,   # [mm]  inter-fraction systematic setup error
    setup_ran     = 2.0,   # [mm]  inter-fraction random setup error
    motion        = 2.0,   # [mm]  intrafraction prostate motion
    igrt          = 1.0,   # [mm]  image registration / IGRT
    mlc           = 1.0,   # [mm]  MLC leaf positioning
)
DOSE_BP = dict(
    tps           = 2.0,   # [%]   TPS dose calculation accuracy
    smallfield    = 2.0,   # [%]   small-field modelling
    output        = 1.0,   # [%]   linac output calibration
    qa            = 2.0,   # [%]   patient-specific QA
    repro         = 1.0,   # [%]   dose delivery reproducibility
)

# Worst-case (WC)
GEO_WC = dict(
    delineation   = 2.3,   # [mm]
    setup_sys     = 2.0,   # [mm]
    setup_ran     = 3.0,   # [mm]
    motion        = 3.0,   # [mm]
    igrt          = 1.5,   # [mm]
    mlc           = 1.0,   # [mm]
)
DOSE_WC = dict(
    tps           = 2.0,   # [%]
    smallfield    = 3.0,   # [%]
    output        = 2.0,   # [%]
)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — MONTE CARLO SETTINGS
# ─────────────────────────────────────────────────────────────────────────────
N_SAMPLES       = 100_000    # [-]   number of simulated patients
RANDOM_SEED     = 42         # [-]   random seed (change for different realisations)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — INTERPOLATION GRID RESOLUTION
# Increasing these values improves accuracy but increases compute time.
# Recommended minimum: N_OFF≥30, N_SFT≥40, N_DOF≥20
# ─────────────────────────────────────────────────────────────────────────────
N_OFF, N_SFT, N_DOF = 40, 50, 25   # grid points: (offset, shift, dose_frac) axes

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — σ_RLT OPTIMISATION SETTINGS
# ─────────────────────────────────────────────────────────────────────────────
SIGMA_RLT_MAX   = 60.0   # [%]   upper bound of search range
SIGMA_RLT_NPTS  = 60     # [-]   points in coarse scan (for MSE plot)
BRENT_XTOL      = 0.05   # [pp]  Brent convergence tolerance (percentage points)

# #############################################################################
# >>>>  END OF USER-CONFIGURABLE VARIABLES  <<<<
# >>>>  DO NOT MODIFY BELOW THIS LINE       <<<<
# #############################################################################

# =============================================================================
# DERIVED CONSTANTS
# =============================================================================

TOTAL_PRESC = D_PRESC * N_FRAC
R_CM        = (3 * V_CC / (4 * np.pi)) ** (1/3)

SG_BP_MM  = np.sqrt(sum(v**2 for v in GEO_BP.values()))
SD_BP_PCT = np.sqrt(sum(v**2 for v in DOSE_BP.values()))
SG_WC_MM  = np.sqrt(sum(v**2 for v in GEO_WC.values()))
SD_WC_PCT = np.sqrt(sum(v**2 for v in DOSE_WC.values()))

BUDGETS = {
    'BP': dict(label='Best-practice', sg_cm=SG_BP_MM/10, sd_frc=SD_BP_PCT/100,
               sg_mm=SG_BP_MM, sd_pct=SD_BP_PCT, color='#27AE60'),
    'WC': dict(label='Worst-case',    sg_cm=SG_WC_MM/10, sd_frc=SD_WC_PCT/100,
               sg_mm=SG_WC_MM, sd_pct=SD_WC_PCT, color='#E63946'),
}

_trexp = truncexpon(b=D_MAX / LAM, loc=0, scale=LAM)

print("=" * 62)
print("TCP EBRT / RLT CALCULATOR WITH σ_RLT MSE MATCHING")
print("=" * 62)
print(f"\nLesion:    V={V_CC} cc,  R={R_CM*10:.3f} mm,  ρ={RHO:.0e} cells/cc")
print(f"           N_clonogens = {RHO*V_CC:.2e}")
print(f"Rx:        {TOTAL_PRESC:.2f} Gy in {N_FRAC} fx  ({D_PRESC:.2f} Gy/fx)")
print(f"α={ALPHA}, β={BETA}, α/β={ALPHA/BETA:.1f} Gy")
print(f"\nBP EBRT:   σ_geo={SG_BP_MM:.3f} mm,  σ_dose={SD_BP_PCT:.3f}%")
print(f"WC EBRT:   σ_geo={SG_WC_MM:.3f} mm,  σ_dose={SD_WC_PCT:.3f}%")
print(f"\nMC:        N={N_SAMPLES:,} patients,  seed={RANDOM_SEED}")

# =============================================================================
# PHYSICS FUNCTIONS
# =============================================================================

def lq_survival(d_per_fx):
    """LQ surviving fraction for dose d_per_fx (Gy/fx) over N_FRAC fractions."""
    return np.exp(-N_FRAC * (ALPHA * d_per_fx + BETA * d_per_fx**2))


def penumbra(r_mm):
    """
    Fitted biexponential dose penumbra beyond PTV boundary.
    r_mm : distance in mm beyond the PTV boundary (r'=max(r-2,0) applied internally)
    Returns fractional dose (0–1).
    """
    rp = np.maximum(r_mm - 2.0, 0.0)
    return 0.956 * (0.957 * np.exp(-rp / 4.63) + 0.043 * np.exp(-rp / 100.0))


def dose_at_voxel(x_global_cm, x_boundary_cm, dose_frac):
    """
    Dose at a tumour voxel.
    x_global_cm   : voxel position along shift axis (cm)
    x_boundary_cm : PTV boundary position = R_CM + offset_cm (cm)
    dose_frac     : fractional dose delivery (1.0 = nominal)
    Returns total dose in Gy.
    """
    d_beyond = x_global_cm - x_boundary_cm   # cm; positive = beyond boundary
    r_mm     = np.maximum(d_beyond * 10.0, 0.0)
    pen      = penumbra(r_mm)
    return np.where(d_beyond <= 0.0,
                    D_PRESC * dose_frac,
                    D_PRESC * dose_frac * pen)


def tcp_voxel_grid(x_off, n_vox, offset_cm, shift_cm, dose_frac):
    """
    Compute TCP for one patient using voxel-level LQ-Poisson model.
    x_off     : x-coordinates of voxels inside sphere (cm array)
    n_vox     : clonogen count per voxel (= ρ × ΔV)
    offset_cm : (d_pos + PTV) / 10  cm  — distance from tumour edge to gradient start
    shift_cm  : geometric shift (cm)
    dose_frac : dose fraction
    """
    x_bnd  = R_CM + offset_cm
    D_vox  = dose_at_voxel(shift_cm + x_off, x_bnd, dose_frac)
    S_vox  = lq_survival(D_vox)
    return np.exp(np.sum(-n_vox * S_vox))


def tcp_rlt(V, dose_gy):
    """RLT TCP for lesion volume V (cc) receiving uniform dose dose_gy (Gy)."""
    S = lq_survival(dose_gy / N_FRAC)
    return np.exp(-RHO * V * S)

# =============================================================================
# VOXEL GRID
# =============================================================================

print("\nBuilding 3-D voxel grid...")
_lin  = np.linspace(-R_CM, R_CM, 40)
_dV   = (_lin[1] - _lin[0]) ** 3
_xx, _yy, _zz = np.meshgrid(_lin, _lin, _lin, indexing='ij')
_ins  = (_xx**2 + _yy**2 + _zz**2) <= R_CM**2
X_OFF = _xx[_ins]           # voxel x-positions (cm)
N_VOX = RHO * _dV           # clonogens per voxel
print(f"  Voxels inside sphere: {_ins.sum()}")

# =============================================================================
# MONTE CARLO DRAWS (shared across all scenarios)
# =============================================================================

print("Sampling Monte Carlo uncertainties...")
rng = np.random.default_rng(RANDOM_SEED)

Z_GEO   = np.abs(rng.standard_normal(N_SAMPLES))   # half-normal base
Z_DOSE  = rng.standard_normal(N_SAMPLES)             # normal base

# Lesion position from mixture PDF
_abut  = rng.random(N_SAMPLES) < P_ABUT
_d_na  = _trexp.rvs(size=N_SAMPLES, random_state=rng)
D_POS  = np.where(_abut, 0.0, _d_na)                # mm: distance to capsule
OFF_MC = (D_POS + PTV) / 10.0                        # cm: offset to PTV boundary

# =============================================================================
# BUILD INTERPOLATION SURFACE
# =============================================================================
# Pre-compute TCP on a 3-D grid of (offset, shift, dose_frac) and interpolate
# for each MC patient — this avoids N_SAMPLES × N_voxels direct evaluations.

print("Building interpolation surface...")
_off_lo  = max(0.001, OFF_MC.min() * 0.95)
_off_hi  = OFF_MC.max() * 1.05
_sft_hi  = min(Z_GEO.max() * BUDGETS['WC']['sg_cm'] * 1.2 + 0.05,
               R_CM + _off_hi + 0.3)
_dof_lo  = max(0.01, 1.0 - 5 * BUDGETS['WC']['sd_frc'])
_dof_hi  = min(1.5,  1.0 + 5 * BUDGETS['WC']['sd_frc'])

g_off = np.linspace(_off_lo, _off_hi, N_OFF)
g_sft = np.linspace(0.0,     _sft_hi, N_SFT)
g_dof = np.linspace(_dof_lo, _dof_hi, N_DOF)

_grid = np.zeros((N_OFF, N_SFT, N_DOF))
for _i, _off in enumerate(g_off):
    for _j, _sft in enumerate(g_sft):
        for _k, _dof in enumerate(g_dof):
            _grid[_i, _j, _k] = tcp_voxel_grid(X_OFF, N_VOX, _off, _sft, _dof)

INTERP = RegularGridInterpolator(
    (g_off, g_sft, g_dof), _grid,
    method='linear', bounds_error=False, fill_value=None
)
print("  Done.")

# =============================================================================
# EBRT TCP DISTRIBUTIONS
# =============================================================================

def compute_ebrt_tcp(budget_key):
    """
    Compute EBRT TCP for N_SAMPLES patients under the given budget.
    Returns array of N_SAMPLES TCP values.
    """
    bv     = BUDGETS[budget_key]
    shifts = Z_GEO  * bv['sg_cm']
    dfracs = np.maximum(1.0 + Z_DOSE * bv['sd_frc'], 0.0)
    pts    = np.stack([OFF_MC, shifts, dfracs], axis=-1)
    return INTERP(pts)


print("\nComputing EBRT TCP distributions...")
ebrt_tcp = {}
for bk, bv in BUDGETS.items():
    tcp_arr = compute_ebrt_tcp(bk)
    ebrt_tcp[bk] = tcp_arr
    print(f"  {bv['label']:16s}: mean={tcp_arr.mean():.5f}  "
          f"P<0.90={(tcp_arr<0.90).mean()*100:.2f}%  "
          f"P<0.50={(tcp_arr<0.50).mean()*100:.2f}%")

# =============================================================================
# RLT TCP DISTRIBUTION
# =============================================================================

def compute_rlt_tcp(sigma_rlt_pct, seed=RANDOM_SEED):
    """
    Compute RLT TCP for N_SAMPLES patients.
    sigma_rlt_pct : dose uncertainty as % of prescription dose (1 SD)
    Returns array of N_SAMPLES TCP values.
    """
    sigma_gy = (sigma_rlt_pct / 100.0) * TOTAL_PRESC
    rng2     = np.random.default_rng(seed)
    doses    = np.maximum(rng2.normal(TOTAL_PRESC, sigma_gy, N_SAMPLES), 0.0)
    return np.array([tcp_rlt(V_CC, d) for d in doses])

# =============================================================================
# σ_RLT MATCHING VIA MSE MINIMISATION
# =============================================================================

def mse_objective(sigma_rlt_pct, ebrt_sorted):
    """
    MSE between sorted RLT and sorted EBRT TCP vectors.
    Sorting aligns the two distributions quantile-by-quantile.
    """
    rlt_sorted = np.sort(compute_rlt_tcp(sigma_rlt_pct))
    return np.mean((rlt_sorted - ebrt_sorted) ** 2)


def find_optimal_sigma_rlt(budget_key):
    """
    Find σ_RLT (%) that minimises MSE between TCP_RLT and TCP_EBRT.
    Returns (opt_sigma_rlt, scan_sigmas, scan_mse).
    """
    ebrt_sorted = np.sort(ebrt_tcp[budget_key])

    # Stage 1: coarse scan
    scan_sigmas = np.linspace(0.0, SIGMA_RLT_MAX, SIGMA_RLT_NPTS)
    scan_mse    = np.array([mse_objective(s, ebrt_sorted) for s in scan_sigmas])

    # Stage 2: Brent bounded minimisation over full interval
    result = minimize_scalar(
        lambda s: mse_objective(s, ebrt_sorted),
        bounds=(0.0, SIGMA_RLT_MAX),
        method='bounded',
        options={'xatol': BRENT_XTOL}
    )
    opt_sigma = result.x

    return opt_sigma, scan_sigmas, scan_mse


print("\nOptimising σ_RLT (coarse scan + Brent refinement)...")
rlt_results = {}
for bk, bv in BUDGETS.items():
    opt, scan_s, scan_m = find_optimal_sigma_rlt(bk)
    rlt_best = np.sort(compute_rlt_tcp(opt))
    rlt_results[bk] = {
        'opt_sigma':   opt,
        'opt_sigma_gy': opt / 100.0 * TOTAL_PRESC,
        'scan_sigmas': scan_s,
        'scan_mse':    scan_m,
        'rlt_best':    rlt_best,
        'mse_at_opt':  scan_m[np.argmin(np.abs(scan_s - opt))],
    }
    print(f"  {bv['label']:16s}: σ_RLT = {opt:.2f}%  "
          f"({opt/100*TOTAL_PRESC:.2f} Gy)  "
          f"RLT mean={rlt_best.mean():.5f}")

# =============================================================================
# SUMMARY TABLE
# =============================================================================

print("\n" + "=" * 65)
print(f"{'SUMMARY':^65}")
print("=" * 65)
print(f"\n{'':30s}  {'Best-practice':>15}  {'Worst-case':>15}")
print("-" * 65)
for lbl, key in [
    ('EBRT mean TCP',         'mean'),
    ('EBRT P(TCP<0.90)',      'p90'),
    ('EBRT P(TCP<0.50)',      'p50'),
    ('σ_RLT (%)',             'opt'),
    ('σ_RLT (Gy)',            'opt_gy'),
]:
    vals = []
    for bk in ['BP','WC']:
        t = ebrt_tcp[bk]
        r = rlt_results[bk]
        if key == 'mean':   v = f"{t.mean()*100:.4f}%"
        elif key == 'p90':  v = f"{(t<0.90).mean()*100:.2f}%"
        elif key == 'p50':  v = f"{(t<0.50).mean()*100:.2f}%"
        elif key == 'opt':  v = f"{r['opt_sigma']:.2f}%"
        elif key == 'opt_gy': v = f"{r['opt_sigma_gy']:.2f} Gy"
        vals.append(v)
    print(f"  {lbl:28s}  {vals[0]:>15}  {vals[1]:>15}")

# =============================================================================
# PLOTTING
# =============================================================================

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11,
    'axes.linewidth': 1.4,
    'axes.spines.top': False, 'axes.spines.right': False,
})

pctiles = np.linspace(0, 100, N_SAMPLES)
C_RLT   = '#E67E22'

fig, axes = plt.subplots(1, 2, figsize=(15, 7))
fig.suptitle(
    f'EBRT TCP vs RLT TCP — σ_RLT MSE Matching\n'
    f'{TOTAL_PRESC:.2f} Gy in {N_FRAC} fx  |  '
    f'V={V_CC} cc  |  ρ={RHO:.0e} cells/cc  |  '
    f'α={ALPHA}, β={BETA}',
    fontsize=12, fontweight='bold', y=1.01
)

# ── Panel 1: Patient percentile vs TCP ────────────────────────────────────────
ax1 = axes[0]
for bk, bv in BUDGETS.items():
    r   = rlt_results[bk]
    s_e = np.sort(ebrt_tcp[bk])
    t_e = ebrt_tcp[bk]
    ax1.plot(pctiles, s_e * 100, color=bv['color'], lw=2.8,
             label=f"EBRT {bv['label']}  "
                   f"(mean={t_e.mean()*100:.2f}%, "
                   f"P<0.90={(t_e<0.90).mean()*100:.1f}%)")
    ax1.fill_between(pctiles, s_e * 100, 90,
                     where=s_e < 0.90, color=bv['color'], alpha=0.10)
    ax1.plot(pctiles, r['rlt_best'] * 100, color=bv['color'],
             lw=2.0, ls='--',
             label=f"RLT match  σ_RLT={r['opt_sigma']:.1f}%  "
                   f"({r['opt_sigma_gy']:.1f} Gy)")

for v, ls, a in [(90, '--', 0.65), (50, ':', 0.45)]:
    ax1.axhline(v, color='#555', lw=1.1, ls=ls, alpha=a)
    ax1.text(101.5, v, f'{v}%', fontsize=9, color='#555', va='center',
             clip_on=False)

ax1.set_xlim(0, 100); ax1.set_ylim(-2, 103)
ax1.set_xlabel('Patient percentile  (%)', fontsize=12)
ax1.set_ylabel('TCP  (%)', fontsize=12)
ax1.set_title('Patient Percentile vs TCP\n(EBRT solid, RLT best-match dashed)',
              fontweight='bold', fontsize=11)
ax1.legend(fontsize=9, loc='lower left', framealpha=0.95)
ax1.xaxis.set_major_locator(mticker.MultipleLocator(10))
ax1.yaxis.set_major_locator(mticker.MultipleLocator(10))
ax1.grid(True, alpha=0.12)

# ── Panel 2: MSE vs σ_RLT ─────────────────────────────────────────────────────
ax2 = axes[1]
for bk, bv in BUDGETS.items():
    r = rlt_results[bk]
    ax2.plot(r['scan_sigmas'], r['scan_mse'], color=bv['color'], lw=2.4,
             label=f"{bv['label']}  σ_RLT={r['opt_sigma']:.1f}%")
    ax2.axvline(r['opt_sigma'], color=bv['color'], lw=1.4, ls='--', alpha=0.75)
    mse_max = max(rlt_results['BP']['scan_mse'].max(),
                  rlt_results['WC']['scan_mse'].max())
    yf = 0.72 if bk == 'BP' else 0.48
    ax2.text(r['opt_sigma'] + 0.5, mse_max * yf,
             f"{r['opt_sigma']:.1f}%",
             fontsize=9.5, color=bv['color'], fontweight='bold')

ax2.set_xlabel('σ_RLT  (% of prescription)', fontsize=12)
ax2.set_ylabel('MSE', fontsize=12)
ax2.set_title('MSE vs σ_RLT\n(minimum = best-match σ_RLT)',
              fontweight='bold', fontsize=11)
ax2.legend(fontsize=10, loc='upper right', framealpha=0.93)
ax2.set_xlim(0, SIGMA_RLT_MAX); ax2.set_ylim(bottom=0)
ax2.grid(True, alpha=0.12)

plt.tight_layout()
plt.savefig('tcp_ebrt_rlt_sigma_match.png', dpi=170, bbox_inches='tight')
plt.savefig('tcp_ebrt_rlt_sigma_match.pdf', bbox_inches='tight')
print("\nPlot saved: tcp_ebrt_rlt_sigma_match.png / .pdf")
print("\nDone.")
