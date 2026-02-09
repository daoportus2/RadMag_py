# -*- coding: utf-8 -*-
"""
Radiative precursor (spherical) with time-dependent shock motion.
CONSTRAINT-AWARE VERSION: Monitors D_0 - x_shock(t) constraint

KEY PHYSICS:
  - Integration domain: z ∈ [0, D_0 - x_shock(t)]
  - CONSTRAINT: D_0 - x_shock(t) > 0 always (shock hasn't reached foam)
  - When D_0 - x_shock(t) → 0: geometry integral → 0, radiation stops
  - D_0 directly controls when/if shock reaches foam!
  - NEW: Time-dependent L_car(t) calculated from T_s(t)

This version adds:
  - Real-time constraint violation monitoring
  - Visual indication of constraint status
  - Warnings when D_0 is too small
  - Plot of D_0 - x_shock(t) evolution
  - TIME-DEPENDENT L_car(t) from shock temperature
"""

import sys
import numpy as np
from pathlib import Path

SHOCK_SOLVER_PATH = Path(r"C:\Users\oportus.d\Documents\RadMag_model\Radiative_codes\RH_fractions_RadMag")
if str(SHOCK_SOLVER_PATH) not in sys.path:
    sys.path.insert(0, str(SHOCK_SOLVER_PATH))

from shock_solver import ShockSolver
# Add this after the ShockSolver import
HENKE_PATH = Path(r"C:\Users\oportus.d\Documents\RadMag_model\opacities")
if str(HENKE_PATH) not in sys.path:
    sys.path.insert(0, str(HENKE_PATH))

from Henke_absorption_function import get_absorption_length
from f_function import calculate_f_factor
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.widgets import Slider, Button
from scipy.optimize import least_squares
from scipy.integrate import cumulative_trapezoid, simpson

plt.close('all')

# ==============================================================
# EXPERIMENTAL CONDITIONS
# ==============================================================

SHOT = 10
T_UPSTREAM_K = 300
T_EXTRAP_START_NS = 0.6  # ← NEW: Extrapolation starting time in ns
X0_SHOCK_FIT = None  # Initial shock position (None = fit automatically, or value in mm)
D0_INPUT_MM = 3.0  # ← ADD THIS: D_0 in millimeters (user input)

if SHOT in [3,8,11]:
    P_UPSTREAM_MBAR = 33
if SHOT in [4,5,6]:
    P_UPSTREAM_MBAR = 100
if SHOT in [7]:
    P_UPSTREAM_MBAR = 150     
if SHOT in [10]:
    P_UPSTREAM_MBAR = 66
if SHOT in [12]:
    P_UPSTREAM_MBAR = 16  
#P_upstream_mbar = P_UPSTREAM_MBAR
Z_UPSTREAM = 54
BASE_SOLVER_DIR = Path(r'C:\Users\oportus.d\Documents\RadMag_model\Ratios\shock_solvers')
UPDATE_INFO = False

# Henke file for your foam composition
henke_file = HENKE_PATH / 'henke_abs_length_CH_60_mg_cc_up_to_1000eV.txt'
# ==============================================================
# Helper functions (same as before)
# ==============================================================

def xenon_density(P_mbar, T_K):
    M_Xe = 131.3e-3
    R = 8.314
    P_Pa = P_mbar * 100
    rho_kg_m3 = P_Pa * M_Xe / (R * T_K)
    return rho_kg_m3


def fit_powerlaw_reduced(t_s, x_m, n_min=0.3, n_max=0.8, n_steps=200, x0_fixed=None):
    """
    Reduced 3-parameter power-law fit: x(t) = x0 + A * t^n
    
    Parameters:
    -----------
    t_s : array
        Time data in seconds
    x_m : array
        Position data in meters
    n_min : float
        Minimum power-law exponent (default 0.3)
    n_max : float
        Maximum power-law exponent (default 0.8)
    n_steps : int
        Number of n values to test (default 200)
    x0_fixed : float or None
        If provided, fix x0 to this value. If None, fit x0 automatically.
    
    Returns:
    --------
    dict with keys: 'x0', 'A', 'n', 'sse'
    """
    t = np.asarray(t_s, dtype=float)
    x = np.asarray(x_m, dtype=float)

    mask = np.isfinite(t) & np.isfinite(x) & (t >= 0.0)
    t = t[mask]
    x = x[mask]

    if t.size < 3:
        return None

    # Grid search over n
    n_values = np.linspace(n_min, n_max, n_steps)
    best_fit = None
    
    if x0_fixed is not None:
        # FIT WITH FIXED x0 (only optimize A and n)
        for n_test in n_values:
            phi = np.power(t, n_test)
            
            # x = x0_fixed + A * t^n  →  A = mean((x - x0_fixed) / t^n)
            A_fit = np.mean((x - x0_fixed) / phi)
            
            # Calculate SSE
            x_pred = x0_fixed + A_fit * phi
            residuals = x - x_pred
            sse = float(np.sum(residuals**2))
            
            if best_fit is None or sse < best_fit['sse']:
                best_fit = {
                    'x0': float(x0_fixed),
                    'A': float(A_fit),
                    'n': float(n_test),
                    'sse': sse
                }
    else:
        # FIT WITH FREE x0 (optimize x0, A, and n)
        for n_test in n_values:
            phi = np.power(t, n_test)
            G = np.column_stack([np.ones_like(phi), phi])
            
            try:
                coeffs, residuals_lsq, rank, s = np.linalg.lstsq(G, x, rcond=None)
                x0_fit, A_fit = coeffs
            except Exception:
                continue
            
            # Calculate SSE
            x_pred = x0_fit + A_fit * phi
            residuals = x - x_pred
            sse = float(np.sum(residuals**2))
            
            if best_fit is None or sse < best_fit['sse']:
                best_fit = {
                    'x0': float(x0_fit),
                    'A': float(A_fit),
                    'n': float(n_test),
                    'sse': sse
                }
    
    if best_fit is None:
        return None
    
    # Refine with scipy optimization
    def model(p, tt):
        if x0_fixed is not None:
            A, n = p
            return x0_fixed + A * np.power(tt, n)
        else:
            x0, A, n = p
            return x0 + A * np.power(tt, n)
    
    def residual(p):
        return model(p, t) - x
    
    if x0_fixed is not None:
        # Only optimize A and n
        p0 = np.array([best_fit['A'], best_fit['n']], dtype=float)
        lb = np.array([0.0, n_min], dtype=float)
        ub = np.array([np.inf, n_max], dtype=float)
        p0[1] = np.clip(p0[1], np.nextafter(n_min, np.inf), np.nextafter(n_max, -np.inf))
        
        try:
            res = least_squares(residual, p0, bounds=(lb, ub), loss="linear")
            A_final, n_final = res.x
            sse_final = float(np.sum(res.fun**2))
            
            return {
                'x0': float(x0_fixed),
                'A': float(A_final),
                'n': float(n_final),
                'sse': sse_final
            }
        except Exception:
            return best_fit
    else:
        # Optimize x0, A, and n
        p0 = np.array([best_fit['x0'], best_fit['A'], best_fit['n']], dtype=float)
        lb = np.array([-np.inf, -np.inf, n_min], dtype=float)
        ub = np.array([np.inf, np.inf, n_max], dtype=float)
        p0[2] = np.clip(p0[2], np.nextafter(n_min, np.inf), np.nextafter(n_max, -np.inf))
        
        try:
            res = least_squares(residual, p0, bounds=(lb, ub), loss="linear")
            x0_final, A_final, n_final = res.x
            sse_final = float(np.sum(res.fun**2))
            
            return {
                'x0': float(x0_final),
                'A': float(A_final),
                'n': float(n_final),
                'sse': sse_final
            }
        except Exception:
            return best_fit


def load_shock_solver(P_mbar, T_K, Z):
    print("\n" + "="*70)
    print("LOADING SHOCKSOLVER")
    print("="*70)
    
    solver_dir = BASE_SOLVER_DIR / "hydro"
    
    solver_pattern = f'solver_Z{Z}_P{P_mbar:.0f}mbar_T{T_K:.0f}K_*.pkl'
    matching_files = list(solver_dir.glob(solver_pattern))
    
    if len(matching_files) == 0:
        raise FileNotFoundError(f"No solver found matching {solver_pattern}")
    
    if len(matching_files) > 1:
        best_solver = None
        best_range = 0
        
        for f in matching_files:
            try:
                v_part = f.stem.split('_v')[-1].replace('kms', '')
                v_min_str, v_max_str = v_part.split('-')
                v_range = float(v_max_str) - float(v_min_str)
                
                if v_range > best_range:
                    best_range = v_range
                    best_solver = f
            except:
                continue
        
        solver_path = best_solver
    else:
        solver_path = matching_files[0]
    
    print(f"✓ Loading: {solver_path.name}")
    solver = ShockSolver.load(str(solver_path))
    print(f"✓ Range: {solver.u0_range[0]/1e3:.1f} - {solver.u0_range[1]/1e3:.1f} km/s")
    print("="*70)
    
    return solver


def Ts_from_us_shocksolver(us_m_s, shock_solver, us_floor=1.0, clip_to_range=True):
    us = np.maximum(np.abs(np.asarray(us_m_s, dtype=float)), float(us_floor))
    
    if clip_to_range:
        us_min = shock_solver.u0_range[0]  
        us_max = shock_solver.u0_range[1]
        us = np.clip(us, us_min, us_max)
    
    results = shock_solver(us)
    return results['T1']
#%%

def compute_intgeom_optimized(t, x_shock, Rs, D0, opacity, frac_t, nptsangle, nptsz):
    """
    Optimized geometry integral with time-dependent frac.
    KEEPS ORIGINAL LOGIC - just optimizes inner loops.
    """
    NT = len(t)
    intgeom = np.zeros(NT, dtype=float)
    
    # Handle frac_t (scalar or array)
    if np.isscalar(frac_t):
        frac_array = np.full(NT, frac_t)
    else:
        frac_array = np.asarray(frac_t)
        if len(frac_array) != NT:
            raise ValueError(f"frac_t length {len(frac_array)} must match time array length {NT}")
    
    # Pre-compute angular grid (SAME for all time steps)
    theta = np.linspace(0, 2*np.pi, nptsangle+1)[:-1]
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    dtheta = 2*np.pi / nptsangle
    
    # Loop over time (KEEP THIS - it's correct!)
    for i in range(NT):
        ddet_i = D0 - x_shock[i]
        
        # === CRITICAL CHECK ===
        if ddet_i <= 0:
            intgeom[i] = 0.0
            continue
        
        # Z-grid for this time step
        z_eval = np.linspace(0, ddet_i, nptsz)
        
        # === VECTORIZED CALCULATION (optimized inner loop) ===
        # Compute radius for all (z, theta) combinations at once
        # Shape: (nptsz, nptsangle)
        r = np.sqrt(Rs**2 + z_eval[:, None]**2 - 2*Rs*z_eval[:, None]*cos_theta[None, :])
        
        # Absorption factor
        abs_factor = np.exp(-opacity * r)
        
        # Geometry factor
        geom = Rs * sin_theta[None, :] / (r**2)
        
        # Integrand
        integrand_theta = geom * abs_factor
        
        # Integrate over theta (for each z)
        integral_theta = simpson(integrand_theta, dx=dtheta, axis=1)
        
        # Integrate over z
        if nptsz > 1:
            intgeom[i] = simpson(integral_theta, x=z_eval) * frac_array[i] / np.pi
        else:
            intgeom[i] = integral_theta[0] * ddet_i * frac_array[i] / np.pi
    
    return intgeom


# ==============================================================
# CONSTRAINT-AWARE PRECURSOR SOLVER WITH TIME-DEPENDENT L_car
# ==============================================================
#%%
def precursor_sph_exact(
    gamma, T0, M, sigma, D0, R,
    npts, rho, Lcar, Rs, Ts, L_abs, frac,
    nptsangle, nptsz,
    shock_fit=None, tmax_user=None, tmin_user=None, rho0=0.5,
    shock_solver=None,
    t_shock_data=None,
    return_diagnostics=False,
    check_constraint=True,
    use_time_dependent_Lcar=True,
    henke_file_path=None,
    P_upstream_mbar=None
):
    
    # Extract shock fit parameters
    x0 = shock_fit["x0"]
    A = shock_fit["A"]
    n = shock_fit["n"]
    
    def x_shock_fit(t_val):
        return x0 + A * np.power(t_val, n)
    
    def us_fit(t_val):
        return A * n * np.power(t_val, n - 1.0)
    
    # Time range
    if tmin_user is not None:
        tmin = tmin_user
    elif t_shock_data is not None:
        tmin = np.nanmin(t_shock_data)
    else:
        tmin = 0.0
    
    tmax = tmax_user if tmax_user is not None else 50e-9
    
    t = np.linspace(tmin, tmax, npts)
    
    # Calculate shock position and velocity
    x_shock = x_shock_fit(t)
    us = us_fit(t)
    
    # === CONSTRAINT CHECK ===
    ddet = D0 - x_shock
    
    constraint_violated = False
    min_ddet = np.min(ddet)
    min_ddet_index = np.argmin(ddet)
    
    if check_constraint:
        if min_ddet <= 0:
            constraint_violated = True
            violation_time = t[min_ddet_index]
            print(f"\n{'!'*70}")
            print(f"❌ CONSTRAINT VIOLATED: D_0 - x_shock(t) ≤ 0")
            print(f"{'!'*70}")
            print(f"  D_0 = {D0*1e3:.3f} mm")
            print(f"  x_shock(max) = {np.max(x_shock)*1e3:.3f} mm")
            print(f"  min[D_0 - x_shock] = {min_ddet*1e6:.1f} µm at t = {violation_time*1e9:.2f} ns")
            print(f"  CONSEQUENCE: Shock has reached (or passed) the foam!")
            print(f"  → Increase D_0 or reduce simulation time")
            print(f"{'!'*70}\n")
        elif min_ddet < 100e-6:  # Warning if < 100 µm
            print(f"\n⚠ WARNING: D_0 - x_shock approaching zero!")
            print(f"  min[D_0 - x_shock] = {min_ddet*1e6:.1f} µm at t = {t[min_ddet_index]*1e9:.2f} ns")
            print(f"  Radiation will be suppressed when gap gets too small\n")
    
    # Compute temperature
    if shock_solver is not None:
        Ts_t = Ts_from_us_shocksolver(us, shock_solver, clip_to_range=True)
    else:
        Ts_t = np.full_like(us, Ts)
    
    # === CALCULATE Ts_eV_t FIRST (needed for both L_car and optical depth) ===
    Ts_eV_t = Ts_t / 11605.0  # Convert K to eV
    
    # === COMPUTE TIME-DEPENDENT L_car(t) FROM T_s(t) ===
    if use_time_dependent_Lcar and henke_file_path is not None:
        Lcar_t = np.zeros_like(Ts_t)
        
        for i, T_eV in enumerate(Ts_eV_t):
            try:
                Lcar_t[i] = get_absorption_length(str(henke_file_path), T_eV, warn_coverage=False)
            except:
                Lcar_t[i] = Lcar  # Fallback to constant if calculation fails
        
        if check_constraint and UPDATE_INFO:
            print(f"\n✓ Using TIME-DEPENDENT L_car(t)")
            print(f"  L_car range: {np.nanmin(Lcar_t)*1e6:.2f} to {np.nanmax(Lcar_t)*1e6:.2f} µm")
            print(f"  L_car(t=0): {Lcar_t[0]*1e6:.2f} µm")
            print(f"  L_car(t=end): {Lcar_t[-1]*1e6:.2f} µm")
    else:
        # Use constant L_car
        Lcar_t = np.full_like(Ts_t, Lcar)
        if check_constraint and UPDATE_INFO:
            print(f"\n✓ Using CONSTANT L_car = {Lcar*1e6:.2f} µm")
    
    # === CALCULATE TIME-DEPENDENT OPTICAL DEPTH ===
    L_ref_um = D0 * 1e6  # Convert D0 from meters to microns

    # Construct Xenon Henke file path based on pressure
    if P_upstream_mbar is not None:
        henke_xe_filename = f'henke_abs_length_Xe_{int(P_upstream_mbar)}mbar_up_to_1000eV.txt'
        henke_xe_path = HENKE_PATH / henke_xe_filename
        
        # Calculate optical depth for each temperature using XENON absorption
        tau_t = np.zeros_like(Ts_eV_t)
        
        for i, T_eV in enumerate(Ts_eV_t):
            try:
                # Use XENON absorption length for optical depth (NOT foam L_car!)
                L_abs_Xe = get_absorption_length(str(henke_xe_path), T_eV, warn_coverage=False)
                tau_t[i] = L_ref_um * 1e-6 / L_abs_Xe  # Convert L_ref to meters, then divide
            except:
                tau_t[i] = np.nan  # Mark as invalid if calculation fails
        
        if check_constraint and UPDATE_INFO:
            print(f"\n✓ OPTICAL DEPTH CALCULATION (Xenon @ {P_upstream_mbar} mbar)")
            print(f"  Using file: {henke_xe_filename}")
            print(f"  τ range: {np.nanmin(tau_t):.3f} to {np.nanmax(tau_t):.3f}")
            print(f"  τ(t=0): {tau_t[0]:.3f}")
            print(f"  τ(t=end): {tau_t[-1]:.3f}")
            if np.nanmean(tau_t) > 1:
                print(f"  System is OPTICALLY THICK (mean τ = {np.nanmean(tau_t):.3f})")
            else:
                print(f"  System is OPTICALLY THIN (mean τ = {np.nanmean(tau_t):.3f})")
    else:
        # Fallback: if pressure not provided, set tau_t to NaN
        tau_t = np.full_like(Ts_eV_t, np.nan)
        if check_constraint and UPDATE_INFO:
            print(f"\n⚠ WARNING: P_upstream_mbar not provided, optical depth not calculated")
    
    # === CALCULATE TIME-DEPENDENT F-FACTOR ===
    if P_upstream_mbar is not None:
        # NEW (VECTORIZED):
        f_factor_t = np.full_like(tau_t, np.nan)
        valid_mask = (tau_t > 0) & ~np.isnan(tau_t)
        
        # Vectorize the function
        calc_f_vec = np.vectorize(calculate_f_factor, otypes=[float])
        
        try:
            f_factor_t[valid_mask] = calc_f_vec(tau_t[valid_mask])
        except:
            pass  # Keep NaN for failures
        
        if check_constraint and UPDATE_INFO:
            print(f"\n✓ F-FACTOR CALCULATION")
            print(f"  f range: {np.nanmin(f_factor_t):.3f} to {np.nanmax(f_factor_t):.3f}")
            print(f"  f(t=0): {f_factor_t[0]:.3f}")
            print(f"  f(t=end): {f_factor_t[-1]:.3f}")
            print(f"  Mean f: {np.nanmean(f_factor_t):.3f}")
        
        # USE TIME-DEPENDENT f-factor as frac
        frac_t = f_factor_t
        
    else:
        f_factor_t = np.full_like(tau_t, np.nan)
        # Fallback to constant frac if no pressure provided
        frac_t = frac
    
    # === COMPUTE GEOMETRY FACTOR (NOW WITH TIME-DEPENDENT frac_t) ===
    opacity = 0.0 if (np.isinf(L_abs) or L_abs <= 0.0) else 1.0 / L_abs
    intgeom = compute_intgeom_optimized(t, x_shock, Rs, D0, opacity, frac_t, nptsangle, nptsz)
    
    # === CALCULATE RADIATIVE FLUX ===
    phi_r = sigma * (Ts_t**4) * intgeom
    
    inted = np.concatenate([[0], cumulative_trapezoid(phi_r, t)])
    
    v_th = np.sqrt(gamma * R * T0 / M)
    
    # === TIME-DEPENDENT mu(t) = rho * L_car(t) ===
    mu_t = rho * Lcar_t
    
    # === Calculate velocity with time-dependent mu ===
    v_prec = np.zeros_like(t)
    # NEW (VECTORIZED):
    v_th_sq = gamma * R * T0 / M
    v_prec = np.sqrt(v_th_sq + (2.0 * inted) / (3.0 * mu_t))
    
    x_prec = np.concatenate([[0], cumulative_trapezoid(v_prec, t)])
    
    # === RETURN RESULTS ===
    if return_diagnostics:
        diagnostics = {
            'phi_r': phi_r,
            'intgeom': intgeom,
            'inted': inted,
            'v_thermal': v_th,
            'mu': mu_t,
            'Lcar_t': Lcar_t,
            'tau_t': tau_t,
            'f_factor_t': f_factor_t,
            'frac_t': frac_t,
            'opacity': opacity,
            'ddet': ddet,
            'constraint_violated': constraint_violated,
            'min_ddet': min_ddet,
            'min_ddet_time': t[min_ddet_index]
        }
        return t, v_prec, x_prec, x_shock, us, Ts_t, diagnostics
    
    return t, v_prec, x_prec, x_shock, us, Ts_t

#%%
# ==============================================================
# Main execution
# ==============================================================

if __name__ == "__main__":
    
    print("="*70)
    print("CONSTRAINT-AWARE VERSION: Monitoring D_0 - x_shock(t)")
    print("WITH TIME-DEPENDENT L_car(t)")
    print("="*70)
    
    shock_solver = load_shock_solver(P_UPSTREAM_MBAR, T_UPSTREAM_K, Z_UPSTREAM)
    
    # Load data
    foam_streak_path = fr"C:\Users\oportus.d\Documents\Experiments\GEKKO2022_choc_rad\foam_pos_streak\shot{SHOT}.xlsx"
    df_foam = pd.read_excel(foam_streak_path)
    t_exp_ns = df_foam["time_ns"].to_numpy(dtype=float)
    x_exp_um = df_foam["position_um"].to_numpy(dtype=float)

    print(f"✓ Foam expansion data: Streak Shadowgraphy")
    print(f"  File: {foam_streak_path}")
    print(f"  Data points: {len(t_exp_ns)}")


    shock_sop1d_path = fr"C:\Users\oportus.d\Documents\Experiments\GEKKO2022_choc_rad\foam_pos_spo1d\shot{SHOT}_pos_shock.xlsx"
    shock_streak_path = fr"C:\Users\oportus.d\Documents\Experiments\GEKKO2022_choc_rad\foam_pos_streak\shot{SHOT}_pos_shock.xlsx"
    
    try:
        df_shock = pd.read_excel(shock_sop1d_path)
        shock_data_source = "SOP1D"
        print(f"✓ Shock position data: {shock_data_source}")
        print(f"  File: {shock_sop1d_path}")
    except FileNotFoundError:
        df_shock = pd.read_excel(shock_streak_path)
        shock_data_source = "Streak"
        print(f"✓ Shock position data: {shock_data_source} (fallback)")
        print(f"  File: {shock_streak_path}")
    
    t_shock_all_ns = df_shock["time_ns"].to_numpy(dtype=float)
    x_shock_all_um = df_shock["position_um"].to_numpy(dtype=float)
    print(f"  Data points: {len(t_shock_all_ns)}")
    print(f"{'='*70}\n")
    # Trim to foam time
    t_foam_max_ns = np.nanmax(t_exp_ns)
    mask = t_shock_all_ns <= t_foam_max_ns
    
    t_shock_ns = t_shock_all_ns[mask]
    x_shock_um = x_shock_all_um[mask]
    
    t_shock_s = t_shock_ns * 1e-9
    x_shock_m = x_shock_um * 1e-6

    # Fit shock
    # NEW:
    # Convert X0_SHOCK_FIT from mm to m if provided
    x0_shock_m = None if X0_SHOCK_FIT is None else X0_SHOCK_FIT * 1e-3
    shock_fit = fit_powerlaw_reduced(t_shock_s, x_shock_m, x0_fixed=x0_shock_m)
    
    # Print fit results
    print(f"\n[SHOCK FIT RESULTS]")
    if X0_SHOCK_FIT is not None:
        print(f"  x0 = {shock_fit['x0']*1e3:.4f} mm (FIXED by user)")
    else:
        print(f"  x0 = {shock_fit['x0']*1e3:.4f} mm (fitted)")
    print(f"  A = {shock_fit['A']:.6e}")
    print(f"  n = {shock_fit['n']:.4f}")
    print(f"  SSE = {shock_fit['sse']:.6e}")

    
    # === CHECK SHOCK POSITION vs D_0 ===
    print(f"\n{'='*70}")
    print(f"INITIAL CONSTRAINT CHECK")
    print(f"{'='*70}")
    
    # Estimate shock position at end of simulation
    t_test = np.linspace(0, t_foam_max_ns*1e-9, 100)
    x_shock_test = shock_fit["x0"] + shock_fit["A"] * np.power(t_test, shock_fit["n"])

    
    x_shock_max_mm = np.max(x_shock_test) * 1e3
    
    print(f"  Maximum shock position: {x_shock_max_mm:.3f} mm")
    print(f"  Default D_0: 3.000 mm")
    print(f"  Recommended D_0 > {x_shock_max_mm + 0.2:.3f} mm (with 0.2mm margin)")
    print(f"{'='*70}\n")
    
    rho0_Xe = xenon_density(P_UPSTREAM_MBAR, T_UPSTREAM_K)

    # === SHOCK POSITION PLOT WITH EARLY-TIME EXTRAPOLATION ===
    # Fit range: covers the actual data
    t_fit_s = np.linspace(np.nanmin(t_shock_s), np.nanmax(t_shock_s), 800)
    x_fit_m = shock_fit["x0"] + shock_fit["A"] * np.power(t_fit_s, shock_fit["n"])

    
    # Extrapolation range: from 0.1 ns to first data point (EARLY TIMES)
    t_extrap_start_ns = T_EXTRAP_START_NS

    t_extrap_end_ns = np.nanmin(t_shock_ns)  # Up to first data point
    t_extrap_s = np.linspace(t_extrap_start_ns*1e-9, t_extrap_end_ns*1e-9, 500)
    x_extrap_m = shock_fit["x0"] + shock_fit["A"] * np.power(t_extrap_s, shock_fit["n"])


    fig_sh, ax_sh = plt.subplots(figsize=(8.0, 5.5))
    
    # Plot extrapolation FIRST (so it appears behind data)
    ax_sh.plot(t_extrap_s*1e9, x_extrap_m*1e6, lw=2.5, color='orange', linestyle='--',
               label=f'Early-time extrapolation ({T_EXTRAP_START_NS:.1f} → {t_extrap_end_ns:.1f} ns)')
    
    # Plot all shock data (before trimming) in gray
    ax_sh.scatter(t_shock_all_ns, x_shock_all_um, s=20, color='lightgray', 
                  alpha=0.5, label=f"{shock_data_source} (all data)")
    
    # Plot trimmed shock data used for fit
    ax_sh.scatter(t_shock_ns, x_shock_um, s=35, color='darkblue',
                  edgecolors='navy', linewidths=1.5, alpha=0.8,
                  label=f"{shock_data_source} (trimmed, t≤{t_foam_max_ns:.1f}ns)")
    
    # Plot fit over data range
    ax_sh.plot(t_fit_s*1e9, x_fit_m*1e6, lw=2.5, color='red',
               label=fr"Fit: $x=x_0 + At^n$  (n={shock_fit['n']:.3f})")
    
    # Add vertical line at foam expansion cutoff
    ax_sh.axvline(t_foam_max_ns, color='green', linestyle='--', linewidth=2,
                  alpha=0.7, label=f"Foam expansion end ({t_foam_max_ns:.1f}ns)")
    
    # Add vertical line at start of data (end of extrapolation)
    ax_sh.axvline(t_extrap_end_ns, color='purple', linestyle=':', linewidth=1.5,
                  alpha=0.7, label=f"First data point ({t_extrap_end_ns:.1f}ns)")

    ax_sh.set_xlabel("t (ns)", fontsize=12)
    ax_sh.set_ylabel("Shock position (µm)", fontsize=12)
    ax_sh.set_title(f"Shock front position ({shock_data_source}, with early-time extrapolation)", 
                    fontsize=13, fontweight='bold')
    ax_sh.grid(True, alpha=0.3)
    ax_sh.legend(fontsize=9)
    
    print(f"\n[EARLY-TIME EXTRAPOLATION INFO]")
    print(f"  Extrapolation range: {T_EXTRAP_START_NS:.2f} to {t_extrap_end_ns:.2f} ns")
    print(f"  Shock position at {T_EXTRAP_START_NS:.2f} ns: {x_extrap_m[0]*1e3:.3f} mm")
    print(f"  Shock position at first data point: {x_extrap_m[-1]*1e3:.3f} mm")
    print(f"  Data range: {np.nanmin(t_shock_ns):.2f} to {np.nanmax(t_shock_ns):.2f} ns")

    # Default parameters
    # Default parameters
    defaults = dict(
        gamma=5/3,
        T0=300.0,
        M=27e-3,
        sigma=5.67e-8,
        D0=D0_INPUT_MM * 1e-3,  # ← CHANGED: Use input variable and convert to meters
        R=8.31,
        npts=400,
        rho=60,
        Lcar=1e-6,
        Rs=500e-6,
        Ts=30.0*11605.0,
        L_abs=450e-6,
        frac=0.67,
        nptsangle=200,
        nptsz=200,
    )
    
    tmax_user = np.nanmax(t_exp_ns) * 1e-9
    tmin_user = T_EXTRAP_START_NS * 1e-9  # Start theoretical calculation # Start theoretical calculation from 0.1 ns

    # Initial calculation WITH TIME-DEPENDENT L_car
    t, v_prec, x_prec, x_sh_fit, us_t, Ts_t, diag_init = precursor_sph_exact(
        **defaults,
        shock_fit=shock_fit,
        tmax_user=tmax_user,
        tmin_user=tmin_user,
        t_shock_data=t_shock_s,
        rho0=rho0_Xe,
        shock_solver=shock_solver,
        return_diagnostics=True,
        use_time_dependent_Lcar=True,
        henke_file_path=henke_file,
        P_upstream_mbar=P_UPSTREAM_MBAR  # ADD THIS
    )

    # === ENHANCED PLOT WITH CONSTRAINT MONITORING ===
    fig = plt.figure(figsize=(14, 8))
    
    # Main plot
    ax_main = plt.subplot2grid((3, 3), (0, 0), rowspan=2, colspan=2)
    
    # Constraint monitor
    ax_constraint = plt.subplot2grid((3, 3), (0, 2), rowspan=2)
    
    # Parameter info
    ax_info = plt.subplot2grid((3, 3), (2, 0), colspan=3)
    
    plt.subplots_adjust(left=0.06, right=0.96, bottom=0.38, top=0.94, hspace=0.3, wspace=0.3)

    # Main plot
    ax_main.scatter(t_exp_ns, x_exp_um, marker='o', s=50, color='darkgreen',
                    edgecolors='green', linewidths=1.5, alpha=0.8,
                    label='Experiment')
    [model_line] = ax_main.plot(t * 1e9, x_prec * 1e6, lw=2.5, color='red',
                                label='Model (time-dep L_car)')

    ax_main.set_xlabel('t (ns)', fontsize=11)
    ax_main.set_ylabel('Position (µm)', fontsize=11)
    ax_main.set_title(f'Shot {SHOT}: Radiative Precursor - P={P_UPSTREAM_MBAR} mbar (TIME-DEP L_car)', 
                      fontsize=12, fontweight='bold')
    ax_main.grid(True, alpha=0.3)
    ax_main.legend(fontsize=10)

    # Constraint monitor plot
    [constraint_line] = ax_constraint.plot(t*1e9, diag_init['ddet']*1e6, lw=2, color='blue')
    ax_constraint.axhline(0, color='red', linestyle='--', linewidth=2, label='Constraint limit')
    ax_constraint.axhline(100, color='orange', linestyle=':', linewidth=1.5, alpha=0.7, label='Warning (100µm)')
    ax_constraint.fill_between(t*1e9, 0, 100, alpha=0.2, color='yellow')
    ax_constraint.fill_between(t*1e9, -500, 0, alpha=0.3, color='red')
    
    ax_constraint.set_xlabel('t (ns)', fontsize=10)
    ax_constraint.set_ylabel('D₀ - x_shock (µm)', fontsize=10)
    ax_constraint.set_title('Constraint Monitor', fontsize=11, fontweight='bold')
    ax_constraint.grid(True, alpha=0.3)
    ax_constraint.legend(fontsize=8)
    ax_constraint.set_ylim(-200, max(500, np.max(diag_init['ddet'])*1e6*1.2))

    # Info text
    info_text = ax_info.text(0.05, 0.5, '', transform=ax_info.transAxes,
                            verticalalignment='center', fontsize=9,
                            family='monospace')
    ax_info.axis('off')

    # Update info display
    def update_info_text(diag):
        constraint_status = "✓ OK" if not diag['constraint_violated'] else "❌ VIOLATED"
        color_code = 'green' if not diag['constraint_violated'] else 'red'
        
        if diag['min_ddet'] < 100e-6 and not diag['constraint_violated']:
            constraint_status = "⚠ WARNING"
            color_code = 'orange'
        
        info_str = f"CONSTRAINT: D₀ - x_shock > 0  [{constraint_status}]\n"
        info_str += f"  min[D₀ - x_shock] = {diag['min_ddet']*1e6:6.1f} µm at t = {diag['min_ddet_time']*1e9:5.2f} ns\n"
        info_str += f"  Radiative flux: φ = {diag['phi_r'][-1]/1e9:6.3f} GW/m²\n"
        info_str += f"  Geometry factor: {diag['intgeom'][-1]:.3e}"
        
        info_text.set_text(info_str)
        info_text.set_color(color_code)

    if UPDATE_INFO:    
        update_info_text(diag_init)

    # Sliders
    axcolor = '0.95'
    slider_h = 0.020
    pad = 0.004
    left = 0.06
    width = 0.90
    ytop = 0.32

    ax_rho    = plt.axes([left, ytop - 0*(slider_h+pad), width, slider_h], facecolor=axcolor)
    ax_Labs   = plt.axes([left, ytop - 1*(slider_h+pad), width, slider_h], facecolor=axcolor)
    ax_Lcar   = plt.axes([left, ytop - 2*(slider_h+pad), width, slider_h], facecolor=axcolor)
    ax_Rs     = plt.axes([left, ytop - 3*(slider_h+pad), width, slider_h], facecolor=axcolor)
    ax_D0     = plt.axes([left, ytop - 4*(slider_h+pad), width, slider_h], facecolor=axcolor)
    ax_frac   = plt.axes([left, ytop - 5*(slider_h+pad), width, slider_h], facecolor=axcolor)

    s_rho   = Slider(ax_rho,  'ρ_foam (mg/cc)', 20, 100, valinit=defaults['rho'], valstep=2.0)
    s_Labs  = Slider(ax_Labs, 'L_abs (µm)',     50, 1500, valinit=defaults['L_abs']*1e6, valstep=10)
    s_Lcar  = Slider(ax_Lcar, 'L_car (µm) [ignored]',     0.2, 50, valinit=defaults['Lcar']*1e6, valstep=0.1)
    s_Rs    = Slider(ax_Rs,   'R_s (µm)',      200, 1000, valinit=defaults['Rs']*1e6, valstep=10)
    
    # D_0 slider with constraint-aware range
    D0_min = max(1.5, x_shock_max_mm + 0.1)
    D0_max = x_shock_max_mm + 2.0
    s_D0 = Slider(ax_D0, 'D_0 (mm)', D0_min, D0_max, 
                  valinit=D0_INPUT_MM,  # ← CHANGED: Use input variable
                  valstep=0.05)
    
    #s_frac  = Slider(ax_frac, 'frac',         0.1, 1.0, valinit=defaults['frac'], valstep=0.01)
    s_frac = Slider(ax_frac, 'frac [IGNORED - using f(t)]', 0.1, 1.0, valinit=defaults['frac'], valstep=0.01)
    bax_reset = plt.axes([0.06, 0.02, 0.10, 0.035])
    btn_reset = Button(bax_reset, 'Reset', color=axcolor, hovercolor='0.9')

    bax_save = plt.axes([0.18, 0.02, 0.10, 0.035])
    btn_save = Button(bax_save, 'Save', color=axcolor, hovercolor='0.9')

    # Store baseline for comparison
    baseline_x_prec = x_prec.copy()
    baseline_v_prec = v_prec.copy()

    def update(val):
        params = dict(defaults)
        params.update({
            'rho': s_rho.val,
            'L_abs': s_Labs.val * 1e-6,
            'Lcar': s_Lcar.val * 1e-6,  # This is ignored when use_time_dependent_Lcar=True
            'Rs': s_Rs.val * 1e-6,
            'D0': s_D0.val * 1e-3,
            'frac': s_frac.val,
        })
    
        if UPDATE_INFO:
            print(f"\n{'='*50}")
            print(f"UPDATE - D_0 = {params['D0']*1e3:.3f} mm")
            print(f"  (Default D_0 = {defaults['D0']*1e3:.3f} mm)")
        
        t_new, v_new, x_new, xs_new, us_new, Ts_new, diag = precursor_sph_exact(
            **params,
            shock_fit=shock_fit,
            tmax_user=tmax_user,
            tmin_user=T_EXTRAP_START_NS * 1e-9,
            t_shock_data=t_shock_s,
            rho0=rho0_Xe,
            shock_solver=shock_solver,
            return_diagnostics=True,
            use_time_dependent_Lcar=True,  # NEW: Always use time-dependent
            henke_file_path=henke_file  # NEW: Provide Henke file
        )

        # === DETAILED DIAGNOSTICS ===
        if UPDATE_INFO:
            print(f"\nDiagnostics:")
            print(f"  D_0 - x_shock: min = {diag['min_ddet']*1e6:.1f} µm, max = {np.max(diag['ddet'])*1e6:.1f} µm")
            print(f"  L_car(t): {np.nanmin(diag['Lcar_t'])*1e6:.2f} to {np.nanmax(diag['Lcar_t'])*1e6:.2f} µm")
            print(f"  intgeom: min = {np.min(diag['intgeom']):.3e}, max = {np.max(diag['intgeom']):.3e}")
            print(f"  φ_rad: initial = {diag['phi_r'][0]/1e9:.3f} GW/m², final = {diag['phi_r'][-1]/1e9:.3f} GW/m²")
            print(f"  E_rad integrated: {diag['inted'][-1]:.3e} J/m²")
            print(f"  v_thermal: {diag['v_thermal']/1e3:.3f} km/s")
            
            # Calculate radiative velocity contribution
            v_rad_sq = (2.0 * diag['inted'][-1]) / (3.0 * diag['mu'][-1])
            v_rad = np.sqrt(max(0, v_rad_sq))
            v_total = v_new[-1]
            
            print(f"  v_rad contribution: {v_rad/1e3:.3f} km/s ({v_rad/diag['v_thermal']*100:.1f}% of thermal)")
            print(f"  v_total(final): {v_total/1e3:.3f} km/s")
            
            # Compare to baseline
            delta_x_final = (x_new[-1] - baseline_x_prec[-1]) * 1e6
            delta_v_final = (v_new[-1] - baseline_v_prec[-1])
            
            print(f"\nChange from baseline:")
            print(f"  Δx(final) = {delta_x_final:+.2f} µm")
            print(f"  Δv(final) = {delta_v_final:+.2f} m/s")
            
            # Check if radiation is significant
            if v_rad < 0.01 * diag['v_thermal']:
                print(f"\n⚠ WARNING: Radiative contribution is < 1% of thermal velocity!")
                print(f"   This means radiation parameters (D_0, L_abs, frac, etc.) will have minimal effect.")
                print(f"   Possible reasons:")
                print(f"   - Shock temperature too low")
                print(f"   - Integration time too short") 
                print(f"   - Geometry factor too small")
                print(f"   - Absorption length too large (medium too transparent)")
            
            print(f"{'='*50}\n")
        
        # Update plots
        model_line.set_data(t_new * 1e9, x_new * 1e6)
        constraint_line.set_data(t_new * 1e9, diag['ddet'] * 1e6)
        
        # Update constraint plot limits
        ax_constraint.set_ylim(-200, max(500, np.max(diag['ddet'])*1e6*1.2))
        
        if UPDATE_INFO:
            update_info_text(diag)
        
        ax_main.relim()
        ax_main.autoscale_view()
        fig.canvas.draw_idle()

    for s in [s_rho, s_Labs, s_Lcar, s_Rs, s_D0, s_frac]:
        s.on_changed(update)

    def do_reset(event):
        for s in [s_rho, s_Labs, s_Lcar, s_Rs, s_D0, s_frac]:
            s.reset()

    btn_reset.on_clicked(do_reset)

    def do_save(event):
        fig.savefig(f"precursor_shot{SHOT}_constraint_aware_timedep.png", dpi=300, bbox_inches='tight')
        print(f"✓ Saved: precursor_shot{SHOT}_constraint_aware_timedep.png")

    btn_save.on_clicked(do_save)

    # === SHOCK DIAGNOSTICS FIGURE: velocity and temperature WITH EARLY-TIME EXTRAPOLATION ===
    t_extrap_start_ns = T_EXTRAP_START_NS

    t_extrap_end_ns = np.nanmin(t_shock_ns)
    t_extrap_diag_s = np.linspace(t_extrap_start_ns*1e-9, t_extrap_end_ns*1e-9, 500)
    
    def us_fit(t_val):
        return shock_fit["A"] * shock_fit["n"] * np.power(t_val, shock_fit["n"] - 1.0)
    
    us_extrap = us_fit(t_extrap_diag_s)
    Ts_extrap = Ts_from_us_shocksolver(us_extrap, shock_solver, clip_to_range=True)
    
    us_km_s = us_t / 1e3
    Ts_eV_t = Ts_t / 11605.0
    
    us_extrap_km_s = us_extrap / 1e3
    Ts_extrap_eV = Ts_extrap / 11605.0

    fig_diag, (ax_us, ax_Ts) = plt.subplots(2, 1, figsize=(7.0, 5.5), sharex=True)
    fig_diag.suptitle(f"Shock diagnostics from {shock_data_source} + ShockSolver - Shot {SHOT}",
                      fontweight='bold')
    
    # Find where data range starts (after extrapolation ends)
    mask_data_only = t >= t_extrap_end_ns * 1e-9
    
    # Velocity plot
    ax_us.plot(t_extrap_diag_s*1e9, us_extrap_km_s, lw=2.5, color='C0', linestyle='--',
               label=f'Extrapolation ({T_EXTRAP_START_NS:.1f}→{t_extrap_end_ns:.1f}ns)')
    ax_us.plot(t[mask_data_only]*1e9, us_km_s[mask_data_only], lw=2.5, color='C0', linestyle='-', 
               label='Data range')
    ax_us.axvline(t_extrap_end_ns, color='purple', linestyle=':', linewidth=1.5,
                  alpha=0.7, label=f'First data point ({t_extrap_end_ns:.1f}ns)')
    ax_us.set_ylabel("u_s (km/s)", fontsize=11)
    ax_us.grid(True, alpha=0.3)
    ax_us.set_title("Shock Velocity", fontsize=10)
    ax_us.legend(fontsize=9)
    
    # Temperature plot
    ax_Ts.plot(t_extrap_diag_s*1e9, Ts_extrap_eV, lw=2.5, color='C1', linestyle='--',
               label=f'Extrapolation ({T_EXTRAP_START_NS:.1f}→{t_extrap_end_ns:.1f}ns)')
    ax_Ts.plot(t[mask_data_only]*1e9, Ts_eV_t[mask_data_only], lw=2.5, color='C1', linestyle='-',
               label='Data range')
    ax_Ts.axvline(t_extrap_end_ns, color='purple', linestyle=':', linewidth=1.5,
                  alpha=0.7, label=f'First data point ({t_extrap_end_ns:.1f}ns)')
    ax_Ts.set_xlabel("time (ns)", fontsize=11)
    ax_Ts.set_ylabel("T_s (eV)", fontsize=11)
    ax_Ts.grid(True, alpha=0.3)
    ax_Ts.set_title("Shock Temperature", fontsize=10)
    ax_Ts.legend(fontsize=9)

    plt.tight_layout()
        
    print(f"\n[EXTRAPOLATED SHOCK PROPERTIES at t={T_EXTRAP_START_NS:.1f}ns]")

    print(f"  u_s({T_EXTRAP_START_NS:.1f}ns) = {us_extrap_km_s[0]:.2f} km/s")
    print(f"  T_s({T_EXTRAP_START_NS:.1f}ns) = {Ts_extrap_eV[0]:.2f} eV")
    print(f"[SHOCK PROPERTIES at first data point t={t_extrap_end_ns:.2f}ns]")
    print(f"  u_s({t_extrap_end_ns:.2f}ns) = {us_extrap_km_s[-1]:.2f} km/s")
    print(f"  T_s({t_extrap_end_ns:.2f}ns) = {Ts_extrap_eV[-1]:.2f} eV")


    # === TIME-AVERAGED SHOCK PROPERTIES ===
    print(f"\n{'='*70}")
    print(f"TIME-AVERAGED SHOCK PROPERTIES")
    print(f"{'='*70}")
    
    # Both averages go up to tmax_user (last foam expansion data point)
    t_end = tmax_user
    
    # 1. FROM FIRST SHOCK DATA POINT to tmax_user (NO extrapolation)
    t_first_shock = np.nanmin(t_shock_s)
    
    # Create time array from first shock data to tmax
    t_range1 = np.linspace(t_first_shock, t_end, 500)
    
    def us_fit_func(t_val):
        return shock_fit["A"] * shock_fit["n"] * np.power(t_val, shock_fit["n"] - 1.0)
    
    us_range1 = us_fit_func(t_range1)
    Ts_range1 = Ts_from_us_shocksolver(us_range1, shock_solver, clip_to_range=True)
    
    dt1 = t_range1[-1] - t_range1[0]
    us_avg1 = np.trapz(us_range1, t_range1) / dt1
    Ts_avg1 = np.trapz(Ts_range1, t_range1) / dt1
    
    print(f"\n[WITHOUT EXTRAPOLATION: {t_first_shock*1e9:.2f} to {t_end*1e9:.2f} ns]")
    print(f"  (From first shock data point to last foam expansion point)")
    print(f"  Time-averaged u_s = {us_avg1/1e3:.3f} km/s")
    print(f"  Time-averaged T_s = {Ts_avg1/11605:.2f} eV ({Ts_avg1:.0f} K)")
    
    # 2. FROM 0.1 ns to tmax_user (WITH extrapolation)
    t_range2 = np.linspace(T_EXTRAP_START_NS*1e-9, t_end, 500)

    us_range2 = us_fit_func(t_range2)
    Ts_range2 = Ts_from_us_shocksolver(us_range2, shock_solver, clip_to_range=True)
    
    dt2 = t_range2[-1] - t_range2[0]
    us_avg2 = np.trapz(us_range2, t_range2) / dt2
    Ts_avg2 = np.trapz(Ts_range2, t_range2) / dt2
    
    print(f"\n[WITH EXTRAPOLATION: {t_range2[0]*1e9:.2f} to {t_end*1e9:.2f} ns]")
    print(f"  (From {T_EXTRAP_START_NS:.2f} ns extrapolation to last foam expansion point)")

    print(f"  Time-averaged u_s = {us_avg2/1e3:.3f} km/s")
    print(f"  Time-averaged T_s = {Ts_avg2/11605:.2f} eV ({Ts_avg2:.0f} K)")
        
    print(f"\n[COMPARISON]")
    print(f"  Δu_s (with extrap - without) = {(us_avg2 - us_avg1)/1e3:+.3f} km/s")
    print(f"  Relative change: {(us_avg2 - us_avg1)/us_avg1*100:+.1f}%")
    print(f"  ΔT_s (with extrap - without) = {(Ts_avg2 - Ts_avg1)/11605:+.2f} eV")
    print(f"  Relative change: {(Ts_avg2 - Ts_avg1)/Ts_avg1*100:+.1f}%")
    print(f"  Extra time included: {(t_first_shock - T_EXTRAP_START_NS*1e-9)*1e9:.2f} ns")
    print(f"{'='*70}\n")
    
    
    # === ABSORPTION LENGTH ANALYSIS ===
    print(f"\n{'='*70}")
    print(f"ABSORPTION LENGTH ANALYSIS (Planck Mean)")
    print(f"{'='*70}")
    
    # Calculate L_abs(t) for the data range
    L_abs_t = np.zeros_like(Ts_t)
    for i, T_eV in enumerate(Ts_eV_t):
        try:
            L_abs_t[i] = get_absorption_length(str(henke_file), T_eV, warn_coverage=False)
        except:
            L_abs_t[i] = np.nan
    
    # Calculate L_abs(t) for extrapolation range  
    L_abs_extrap = np.zeros_like(Ts_extrap)
    for i, T_eV in enumerate(Ts_extrap_eV):
        try:
            L_abs_extrap[i] = get_absorption_length(str(henke_file), T_eV, warn_coverage=False)
        except:
            L_abs_extrap[i] = np.nan
    
    # Convert to microns for display
    L_abs_t_um = L_abs_t * 1e6
    L_abs_extrap_um = L_abs_extrap * 1e6
    
    # === PLOTS ===
    
    # Mask for data only (after extrapolation)
    mask_data_only = t >= t_extrap_end_ns * 1e-9
    
    # 1. Temporal evolution of L_abs
    fig_Labs_t, ax_Labs_t = plt.subplots(figsize=(8, 5))
    ax_Labs_t.plot(t_extrap_diag_s*1e9, L_abs_extrap_um, lw=2.5, color='C2', linestyle='--',
                   label=f'Extrapolation ({T_EXTRAP_START_NS:.1f}→{t_extrap_end_ns:.1f}ns)')
    ax_Labs_t.plot(t[mask_data_only]*1e9, L_abs_t_um[mask_data_only], lw=2.5, color='C2', linestyle='-',
                   label='Data range')
    ax_Labs_t.axvline(t_extrap_end_ns, color='purple', linestyle=':', linewidth=1.5,
                      alpha=0.7, label=f'First data point ({t_extrap_end_ns:.1f}ns)')
    ax_Labs_t.set_xlabel('time (ns)', fontsize=11)
    ax_Labs_t.set_ylabel('L_car (µm)', fontsize=11)
    ax_Labs_t.set_title(f'L_car(t) vs Time - Shot {SHOT} [TIME-DEPENDENT]', fontsize=12, fontweight='bold')
    ax_Labs_t.grid(True, alpha=0.3)
    ax_Labs_t.legend(fontsize=9)
    plt.tight_layout()
    
    # 2. L_abs vs Shock Temperature
    fig_Labs_Ts, ax_Labs_Ts = plt.subplots(figsize=(8, 5))
    ax_Labs_Ts.plot(Ts_extrap_eV, L_abs_extrap_um, lw=2.5, color='C2', linestyle='--',
                    label='Extrapolation')
    ax_Labs_Ts.plot(Ts_eV_t[mask_data_only], L_abs_t_um[mask_data_only], lw=2.5, color='C2', linestyle='-',
                    label='Data range')
    ax_Labs_Ts.axvline(Ts_eV_t[mask_data_only][0], color='purple', linestyle=':', linewidth=1.5,
                       alpha=0.7, label=f'First data point')
    ax_Labs_Ts.set_xlabel('T_shock (eV)', fontsize=11)
    ax_Labs_Ts.set_ylabel('L_car (µm)', fontsize=11)
    ax_Labs_Ts.set_title(f'L_car vs Shock Temperature - Shot {SHOT}', 
                         fontsize=12, fontweight='bold')
    ax_Labs_Ts.grid(True, alpha=0.3)
    ax_Labs_Ts.legend(fontsize=9)
    plt.tight_layout()
    
    # 3. L_abs vs Shock Velocity  
    fig_Labs_us, ax_Labs_us = plt.subplots(figsize=(8, 5))
    ax_Labs_us.plot(us_extrap_km_s, L_abs_extrap_um, lw=2.5, color='C2', linestyle='--',
                    label='Extrapolation')
    ax_Labs_us.plot(us_km_s[mask_data_only], L_abs_t_um[mask_data_only], lw=2.5, color='C2', linestyle='-',
                    label='Data range')
    ax_Labs_us.axvline(us_km_s[mask_data_only][0], color='purple', linestyle=':', linewidth=1.5,
                       alpha=0.7, label=f'First data point')
    ax_Labs_us.set_xlabel('u_shock (km/s)', fontsize=11)
    ax_Labs_us.set_ylabel('L_car (µm)', fontsize=11)
    ax_Labs_us.set_title(f'L_car vs Shock Velocity - Shot {SHOT}', 
                         fontsize=12, fontweight='bold')
    ax_Labs_us.grid(True, alpha=0.3)
    ax_Labs_us.legend(fontsize=9)
    plt.tight_layout()
    
    # === TIME-AVERAGED ABSORPTION LENGTH ===
    
    # 1. WITHOUT EXTRAPOLATION (from first shock data point to tmax)
    L_abs_range1 = np.zeros_like(t_range1)
    for i, T_K in enumerate(Ts_range1):
        T_eV = T_K / 11605.0
        try:
            L_abs_range1[i] = get_absorption_length(str(henke_file), T_eV, warn_coverage=False)
        except:
            L_abs_range1[i] = np.nan
    
    L_abs_avg1 = np.trapz(L_abs_range1, t_range1) / dt1
    
    # 2. WITH EXTRAPOLATION (from 0.1 ns to tmax)
    L_abs_range2 = np.zeros_like(t_range2)
    for i, T_K in enumerate(Ts_range2):
        T_eV = T_K / 11605.0
        try:
            L_abs_range2[i] = get_absorption_length(str(henke_file), T_eV, warn_coverage=False)
        except:
            L_abs_range2[i] = np.nan
    
    L_abs_avg2 = np.trapz(L_abs_range2, t_range2) / dt2
    
    print(f"\n[WITHOUT EXTRAPOLATION: {t_first_shock*1e9:.2f} to {t_end*1e9:.2f} ns]")
    print(f"  (From first shock data point to last foam expansion point)")
    print(f"  Time-averaged L_car = {L_abs_avg1*1e6:.2f} µm ({L_abs_avg1:.6e} m)")
    print(f"  L_car range: {np.nanmin(L_abs_range1)*1e6:.2f} to {np.nanmax(L_abs_range1)*1e6:.2f} µm")
    
    print(f"\n[WITH EXTRAPOLATION: {t_range2[0]*1e9:.2f} to {t_end*1e9:.2f} ns]")
    print(f"  (From {T_EXTRAP_START_NS:.2f} ns extrapolation to last foam expansion point)")
    print(f"  Time-averaged L_car = {L_abs_avg2*1e6:.2f} µm ({L_abs_avg2:.6e} m)")
    print(f"  L_car range: {np.nanmin(L_abs_range2)*1e6:.2f} to {np.nanmax(L_abs_range2)*1e6:.2f} µm")
    
    print(f"\n[COMPARISON]")
    print(f"  ΔL_car (with extrap - without) = {(L_abs_avg2 - L_abs_avg1)*1e6:+.2f} µm")
    print(f"  Relative change: {(L_abs_avg2 - L_abs_avg1)/L_abs_avg1*100:+.1f}%")
    print(f"{'='*70}\n")

    
    # === DIAGNOSTIC FIGURE: Show why D_0 matters ===
    if UPDATE_INFO:
        fig_d0, axes_d0 = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
        fig_d0.suptitle(f'Why D_0 Matters: Shot {SHOT}', fontsize=14, fontweight='bold')
    
        # Test multiple D_0 values
        D0_test_values = np.linspace(x_shock_max_mm, x_shock_max_mm + 1.5, 5)
        colors_d0 = plt.cm.viridis(np.linspace(0, 1, len(D0_test_values)))
    
        for i, D0_test in enumerate(D0_test_values):
            params_test = dict(defaults)
            params_test['D0'] = D0_test * 1e-3
            
            t_test, _, _, _, _, _, diag_test = precursor_sph_exact(
                **params_test,
                shock_fit=shock_fit,
                tmax_user=tmax_user,
                tmin_user=T_EXTRAP_START_NS * 1e-9,
                t_shock_data=t_shock_s,
                rho0=rho0_Xe,
                shock_solver=shock_solver,
                return_diagnostics=True,
                check_constraint=False,
                use_time_dependent_Lcar=True,
                henke_file_path=henke_file
            )
            
            label = f'D₀ = {D0_test:.2f} mm'
            
            axes_d0[0].plot(t_test*1e9, diag_test['ddet']*1e6, lw=2, color=colors_d0[i], label=label)
            axes_d0[1].plot(t_test*1e9, diag_test['intgeom'], lw=2, color=colors_d0[i])
            axes_d0[2].plot(t_test*1e9, diag_test['phi_r']/1e9, lw=2, color=colors_d0[i])
    
        axes_d0[0].axhline(0, color='red', linestyle='--', linewidth=2, alpha=0.7)
        axes_d0[0].set_ylabel('D₀ - x_shock (µm)', fontsize=11)
        axes_d0[0].set_title('Constraint Evolution', fontsize=11)
        axes_d0[0].grid(True, alpha=0.3)
        axes_d0[0].legend(fontsize=9)
    
        axes_d0[1].set_ylabel('Geometry Factor', fontsize=11)
        axes_d0[1].set_yscale('log')
        axes_d0[1].set_title('Effect on Geometry Integral', fontsize=11)
        axes_d0[1].grid(True, alpha=0.3)
    
        axes_d0[2].set_ylabel('φ_rad (GW/m²)', fontsize=11)
        axes_d0[2].set_xlabel('time (ns)', fontsize=11)
        axes_d0[2].set_title('Effect on Radiative Flux', fontsize=11)
        axes_d0[2].grid(True, alpha=0.3)
    
        plt.tight_layout()

    if UPDATE_INFO:
        print("\n" + "="*70)
        print("✓ CONSTRAINT-AWARE VERSION READY WITH TIME-DEPENDENT L_car")
        print("="*70)
        print("Key insights:")
        print("  1. D_0 sets the integration domain: z ∈ [0, D_0 - x_shock(t)]")
        print("  2. As D_0 - x_shock → 0, geometry factor → 0")
        print("  3. Small D_0: radiation turns off early in time")
        print("  4. Large D_0: radiation persists throughout simulation")
        print("  5. L_car(t) now varies with T_s(t) from Planck mean")
        print("")
        print("Watch the 'Constraint Monitor' panel when adjusting D_0!")
        print("="*70)

    plt.show()
    
    
    #%%
    
    # === FIGURE: Experimental data with 6 L_car variations (CONSTANT L_car) ===
    print(f"\n{'='*70}")
    print(f"GENERATING L_car SENSITIVITY FIGURE (CONSTANT L_car)")
    print(f"{'='*70}")
    
    # Set pressure-dependent L_abs and frac
    if P_UPSTREAM_MBAR == 33:
        L_abs_fixed = 232e-6  # m
        frac_fixed = 0.515
    elif P_UPSTREAM_MBAR == 66:
        L_abs_fixed = 451e-6  # m
        frac_fixed = 0.73
    elif P_UPSTREAM_MBAR == 16:
        L_abs_fixed = 165e-6  # m
        frac_fixed = 0.318
    elif P_UPSTREAM_MBAR == 100:
        L_abs_fixed = 855e-6  # m
        frac_fixed = 0.844
    elif P_UPSTREAM_MBAR == 150:
        L_abs_fixed = 969e-6  # m
        frac_fixed = 0.928
    else:
        # Fallback for other pressures
        L_abs_fixed = 450e-6  # m
        frac_fixed = 0.67
    
    print(f"  Using L_abs = {L_abs_fixed*1e6:.0f} µm (pressure-dependent)")
    print(f"  Using frac = {frac_fixed:.3f} (pressure-dependent)")
    
    # Calculate the 6 L_car values from absorption length statistics
    Lcar_values = {
        'Time avg (no extrap)': L_abs_avg1,
        'Time avg (with extrap)': L_abs_avg2,
        'Max (no extrap)': np.nanmax(L_abs_range1),
        'Max (with extrap)': np.nanmax(L_abs_range2),
        'Min (no extrap)': np.nanmin(L_abs_range1),
        'Min (with extrap)': np.nanmin(L_abs_range2),
    }
    
    print(f"\nL_car values (from absorption length analysis):")
    for label, value in Lcar_values.items():
        print(f"  {label:25s}: {value*1e6:6.2f} µm")
    
    # Create figure
    fig_Lcar, ax_Lcar = plt.subplots(figsize=(10, 6))
    
    # Plot experimental data
    ax_Lcar.scatter(t_exp_ns, x_exp_um, marker='o', s=80, color='black',
                    edgecolors='darkgray', linewidths=2, alpha=1.0, zorder=10,
                    label='Experiment')
    
    # Define colors for the 6 curves
    colors_lcar = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
    
    # Run model for each CONSTANT L_car value
    for idx, (label, Lcar_val) in enumerate(Lcar_values.items()):
        params_Lcar = dict(defaults)
        params_Lcar.update({
            'Lcar': Lcar_val,
            'L_abs': L_abs_fixed,
            'frac': frac_fixed,
        })
        
        t_model, v_model, x_model, _, _, _, _ = precursor_sph_exact(
            **params_Lcar,
            shock_fit=shock_fit,
            tmax_user=tmax_user,
            tmin_user=tmin_user,
            t_shock_data=t_shock_s,
            rho0=rho0_Xe,
            shock_solver=shock_solver,
            return_diagnostics=True,
            check_constraint=False,
            use_time_dependent_Lcar=False,  # Use CONSTANT L_car for sensitivity
            henke_file_path=henke_file
        )
        
        ax_Lcar.plot(t_model*1e9, x_model*1e6, lw=2, color=colors_lcar[idx],
                     label=f'{label}: L_car={Lcar_val*1e6:.1f}µm', alpha=0.8)
    
    ax_Lcar.set_xlabel('t (ns)', fontsize=12)
    ax_Lcar.set_ylabel('Position (µm)', fontsize=12)
    ax_Lcar.set_title(f'Shot {SHOT}: L_car Sensitivity (CONSTANT, P={P_UPSTREAM_MBAR} mbar, L_abs={L_abs_fixed*1e6:.0f}µm, frac={frac_fixed:.3f})', 
                      fontsize=11, fontweight='bold')
    ax_Lcar.grid(True, alpha=0.3)
    ax_Lcar.legend(fontsize=9, loc='best')
    plt.tight_layout()
    
    print(f"✓ L_car sensitivity figure created (constant L_car values)")
    print(f"{'='*70}\n")    
        
    plt.show()
#%%

    #%%
    
    # === FIGURE: Experimental data with TIME-DEPENDENT L_car(t) ===
    print(f"\n{'='*70}")
    print(f"GENERATING TIME-DEPENDENT L_car FIGURE")
    print(f"{'='*70}")
    
    # Set pressure-dependent L_abs and frac
    if P_UPSTREAM_MBAR == 33:
        L_abs_fixed = 232e-6  # m
        frac_fixed = 0.515
    elif P_UPSTREAM_MBAR == 66:
        L_abs_fixed = 451e-6  # m
        frac_fixed = 0.73
    elif P_UPSTREAM_MBAR == 16:
        L_abs_fixed = 165e-6  # m
        frac_fixed = 0.318
    elif P_UPSTREAM_MBAR == 100:
        L_abs_fixed = 855e-6  # m
        frac_fixed = 0.844
    elif P_UPSTREAM_MBAR == 150:
        L_abs_fixed = 969e-6  # m
        frac_fixed = 0.928
    else:
        # Fallback for other pressures
        L_abs_fixed = 450e-6  # m
        frac_fixed = 0.67
    
    print(f"  Using L_abs = {L_abs_fixed*1e6:.0f} µm (pressure-dependent)")
    print(f"  Using frac = {frac_fixed:.3f} (pressure-dependent)")
    print(f"  Using TIME-DEPENDENT L_car(t) from T_s(t)")
    
    # Create figure
    fig_timedep, ax_timedep = plt.subplots(figsize=(10, 6))
    
    # Plot experimental data
    ax_timedep.scatter(t_exp_ns, x_exp_um, marker='o', s=80, color='black',
                       edgecolors='darkgray', linewidths=2, alpha=1.0, zorder=10,
                       label='Experiment')
    
    # Run model with TIME-DEPENDENT L_car and pressure-dependent parameters
    params_timedep = dict(defaults)
    params_timedep.update({
        'L_abs': L_abs_fixed,
        'frac': frac_fixed,
    })
    
    t_timedep, v_timedep, x_timedep, _, _, _, diag_timedep = precursor_sph_exact(
        **params_timedep,
        shock_fit=shock_fit,
        tmax_user=tmax_user,
        tmin_user=tmin_user,
        t_shock_data=t_shock_s,
        rho0=rho0_Xe,
        shock_solver=shock_solver,
        return_diagnostics=True,
        check_constraint=False,
        use_time_dependent_Lcar=True,  # TIME-DEPENDENT!
        henke_file_path=henke_file
    )
    
    # Plot model
    ax_timedep.plot(t_timedep*1e9, x_timedep*1e6, lw=3, color='red',
                    label=f'Model (time-dep L_car)', alpha=0.9)
    
    # Add text box with parameters
    param_text = f"L_abs = {L_abs_fixed*1e6:.0f} µm\n"
    param_text += f"frac = {frac_fixed:.3f}\n"
    param_text += f"L_car(t): {np.nanmin(diag_timedep['Lcar_t'])*1e6:.1f}-{np.nanmax(diag_timedep['Lcar_t'])*1e6:.1f} µm\n"
    param_text += f"ρ_foam = {defaults['rho']:.0f} mg/cc\n"
    param_text += f"R_s = {defaults['Rs']*1e6:.0f} µm"
    
    ax_timedep.text(0.98, 0.02, param_text, transform=ax_timedep.transAxes,
                    fontsize=10, verticalalignment='bottom', horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                    family='monospace')
    
    ax_timedep.set_xlabel('t (ns)', fontsize=12)
    ax_timedep.set_ylabel('Position (µm)', fontsize=12)
    ax_timedep.set_title(f'Shot {SHOT}: Time-Dependent L_car(t) Model (P={P_UPSTREAM_MBAR} mbar)', 
                         fontsize=12, fontweight='bold')
    ax_timedep.grid(True, alpha=0.3)
    ax_timedep.legend(fontsize=11, loc='upper left')
    plt.tight_layout()
    
    print(f"✓ Time-dependent L_car figure created")
    print(f"  L_car range: {np.nanmin(diag_timedep['Lcar_t'])*1e6:.2f} to {np.nanmax(diag_timedep['Lcar_t'])*1e6:.2f} µm")
    print(f"  Final position (model): {x_timedep[-1]*1e6:.2f} µm")
    print(f"  Final position (experiment): {x_exp_um[-1]:.2f} µm")
    print(f"  Difference: {(x_timedep[-1]*1e6 - x_exp_um[-1]):.2f} µm")
    print(f"{'='*70}\n")
    
    plt.show()
#%%
#%%
    
    # === COMBINED FIGURE: Time-dependent + 6 constant L_car variations ===
    print(f"\n{'='*70}")
    print(f"GENERATING COMBINED FIGURE (TIME-DEP + CONSTANT L_car)")
    print(f"{'='*70}")
    
    # Create figure
    fig_combined, ax_combined = plt.subplots(figsize=(12, 7))
    
    # Plot experimental data
    ax_combined.scatter(t_exp_ns, x_exp_um, marker='o', s=100, color='black',
                        edgecolors='darkgray', linewidths=2.5, alpha=1.0, zorder=10,
                        label='Experiment')
    
    # Define colors for the 6 CONSTANT L_car curves (lighter/transparent)
    colors_const = ['blue', 'cyan', 'green', 'orange', 'purple', 'brown']
    
    # Plot 6 CONSTANT L_car curves (from sensitivity analysis)
    print(f"\nRunning 6 constant L_car models...")
    for idx, (label, Lcar_val) in enumerate(Lcar_values.items()):
        params_const = dict(defaults)
        params_const.update({
            'Lcar': Lcar_val,
            'L_abs': L_abs_fixed,
            'frac': frac_fixed,
        })
        
        t_const, v_const, x_const, _, _, _, _ = precursor_sph_exact(
            **params_const,
            shock_fit=shock_fit,
            tmax_user=tmax_user,
            tmin_user=tmin_user,
            t_shock_data=t_shock_s,
            rho0=rho0_Xe,
            shock_solver=shock_solver,
            return_diagnostics=True,
            check_constraint=False,
            use_time_dependent_Lcar=False,  # CONSTANT
            henke_file_path=henke_file
        )
        
        # Plot with thinner lines and transparency
        ax_combined.plot(t_const*1e9, x_const*1e6, lw=1.5, color=colors_const[idx],
                         linestyle='--', alpha=0.5,
                         label=f'Const: {label} ({Lcar_val*1e6:.1f}µm)')
    
    # Plot TIME-DEPENDENT L_car curve (MAIN MODEL - thick red line)
    print(f"\nRunning time-dependent L_car model...")
    params_timedep_combined = dict(defaults)
    params_timedep_combined.update({
        'L_abs': L_abs_fixed,
        'frac': frac_fixed,
    })
    
    t_td, v_td, x_td, _, _, _, diag_td = precursor_sph_exact(
        **params_timedep_combined,
        shock_fit=shock_fit,
        tmax_user=tmax_user,
        tmin_user=tmin_user,
        t_shock_data=t_shock_s,
        rho0=rho0_Xe,
        shock_solver=shock_solver,
        return_diagnostics=True,
        check_constraint=False,
        use_time_dependent_Lcar=True,  # TIME-DEPENDENT
        henke_file_path=henke_file
    )
    
    # Plot TIME-DEPENDENT with thick red line
    ax_combined.plot(t_td*1e9, x_td*1e6, lw=3.5, color='red',
                     label=f'TIME-DEP L_car(t): {np.nanmin(diag_td["Lcar_t"])*1e6:.1f}-{np.nanmax(diag_td["Lcar_t"])*1e6:.1f}µm',
                     alpha=0.95, zorder=9)
    
    # Add text box with parameters
    param_text_combined = f"FIXED PARAMETERS:\n"
    param_text_combined += f"L_abs = {L_abs_fixed*1e6:.0f} µm\n"
    param_text_combined += f"frac = {frac_fixed:.3f}\n"
    param_text_combined += f"ρ_foam = {defaults['rho']:.0f} mg/cc\n"
    param_text_combined += f"R_s = {defaults['Rs']*1e6:.0f} µm\n"
    param_text_combined += f"D_0 = {defaults['D0']*1e3:.2f} mm"
    
    ax_combined.text(0.02, 0.98, param_text_combined, transform=ax_combined.transAxes,
                     fontsize=9, verticalalignment='top', horizontalalignment='left',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.85),
                     family='monospace')
    
    ax_combined.set_xlabel('t (ns)', fontsize=13)
    ax_combined.set_ylabel('Position (µm)', fontsize=13)
    ax_combined.set_title(f'Shot {SHOT}: Time-Dependent vs Constant L_car Models (P={P_UPSTREAM_MBAR} mbar)', 
                          fontsize=13, fontweight='bold')
    ax_combined.grid(True, alpha=0.3)
    ax_combined.legend(fontsize=8, loc='lower right', ncol=1)
    plt.tight_layout()
    
    print(f"✓ Combined figure created")
    print(f"\n[TIME-DEPENDENT MODEL]")
    print(f"  L_car range: {np.nanmin(diag_td['Lcar_t'])*1e6:.2f} to {np.nanmax(diag_td['Lcar_t'])*1e6:.2f} µm")
    print(f"  Final position: {x_td[-1]*1e6:.2f} µm")
    print(f"  Error vs experiment: {(x_td[-1]*1e6 - x_exp_um[-1]):.2f} µm ({abs(x_td[-1]*1e6 - x_exp_um[-1])/x_exp_um[-1]*100:.1f}%)")
    
    print(f"\n[CONSTANT L_car MODELS - Final positions]")
    for idx, (label, Lcar_val) in enumerate(Lcar_values.items()):
        # Quick recalculation just for final position
        params_check = dict(defaults)
        params_check.update({'Lcar': Lcar_val, 'L_abs': L_abs_fixed, 'frac': frac_fixed})
        t_c, _, x_c, _, _, _, _ = precursor_sph_exact(
            **params_check, shock_fit=shock_fit, tmax_user=tmax_user, tmin_user=tmin_user,
            t_shock_data=t_shock_s, rho0=rho0_Xe, shock_solver=shock_solver,
            return_diagnostics=True, check_constraint=False,
            use_time_dependent_Lcar=False, henke_file_path=henke_file
        )
        error = x_c[-1]*1e6 - x_exp_um[-1]
        print(f"  {label:25s} (L_car={Lcar_val*1e6:6.1f}µm): {x_c[-1]*1e6:7.2f} µm (Δ={error:+6.2f}µm)")
    
    print(f"{'='*70}\n")
    
    plt.show()
#%%

#%%
    # === OPTICAL DEPTH TEMPORAL EVOLUTION PLOT ===
    # === OPTICAL DEPTH TEMPORAL EVOLUTION PLOT ===
    fig_tau, ax_tau = plt.subplots(figsize=(8, 5))
    
    # Extract tau_t from the initial diagnostics
    tau_t_plot = diag_init['tau_t']  # Get from diagnostics dictionary
    
    # Find where data range starts (after extrapolation ends)
    mask_data_only = t >= t_extrap_end_ns * 1e-9
    mask_extrap = t < t_extrap_end_ns * 1e-9
    
    # Plot extrapolation region (dashed line)
    ax_tau.plot(t[mask_extrap]*1e9, tau_t_plot[mask_extrap], lw=2.5, color='purple', 
                linestyle='--', label=f'τ(t) - Extrapolation ({T_EXTRAP_START_NS:.1f}→{t_extrap_end_ns:.1f}ns)')
    
    # Plot data range (solid line)
    ax_tau.plot(t[mask_data_only]*1e9, tau_t_plot[mask_data_only], lw=2.5, color='purple', 
                linestyle='-', label='τ(t) - Data range')
    
    # Add vertical line at transition
    ax_tau.axvline(t_extrap_end_ns, color='purple', linestyle=':', linewidth=1.5,
                   alpha=0.7, label=f'First data point ({t_extrap_end_ns:.1f}ns)')
    
    # Horizontal line at τ = 1
    ax_tau.axhline(1, color='red', linestyle='--', linewidth=2, 
                   label='τ = 1 (optically thick/thin boundary)')
    
    # Add shaded regions
    ax_tau.fill_between(t*1e9, 0, 1, alpha=0.2, color='green', label='Optically thin (τ < 1)')
    ax_tau.fill_between(t*1e9, 1, np.max(tau_t_plot)*1.1, alpha=0.2, color='red', 
                        label='Optically thick (τ > 1)')
    
    ax_tau.set_xlabel('time (ns)', fontsize=11)
    ax_tau.set_ylabel('Optical Depth τ', fontsize=11)
    ax_tau.set_title(f'Temporal Evolution of Optical Depth - Shot {SHOT} (P={P_UPSTREAM_MBAR} mbar)', 
                     fontsize=12, fontweight='bold')
    ax_tau.grid(True, alpha=0.3)
    ax_tau.legend(fontsize=8, loc='best')
    ax_tau.set_ylim(0, np.max(tau_t_plot)*1.1)
    
    # Add statistics text box
    stats_text = f"τ_mean = {np.nanmean(tau_t_plot):.3f}\n"
    stats_text += f"τ_min = {np.nanmin(tau_t_plot):.3f}\n"
    stats_text += f"τ_max = {np.nanmax(tau_t_plot):.3f}\n"
    stats_text += f"L_ref = D_0 = {D0_INPUT_MM*1e3:.1f} µm\n"
    stats_text += f"Xenon @ {P_UPSTREAM_MBAR} mbar"
    
    ax_tau.text(0.98, 0.98, stats_text, transform=ax_tau.transAxes,
                fontsize=9, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                family='monospace')
    
    plt.tight_layout()
#%%
    # === TIME-AVERAGED OPTICAL DEPTH ===
    print(f"\n{'='*70}")
    print(f"TIME-AVERAGED OPTICAL DEPTH")
    print(f"{'='*70}")
    
    # Both averages go up to tmax_user (last foam expansion data point)
    t_end = tmax_user
    
    # 1. FROM FIRST SHOCK DATA POINT to tmax_user (NO extrapolation)
    t_first_shock = np.nanmin(t_shock_s)
    
    # Create time array from first shock data to tmax
    t_range1 = np.linspace(t_first_shock, t_end, 500)
    
    # Calculate optical depth for range1
    tau_range1 = np.zeros_like(t_range1)
    henke_xe_filename = f'henke_abs_length_Xe_{int(P_UPSTREAM_MBAR)}mbar_up_to_1000eV.txt'
    henke_xe_path = HENKE_PATH / henke_xe_filename
    
    # Get temperatures for range1
    us_range1_tau = shock_fit["A"] * shock_fit["n"] * np.power(t_range1, shock_fit["n"] - 1.0)
    Ts_range1_tau = Ts_from_us_shocksolver(us_range1_tau, shock_solver, clip_to_range=True)
    Ts_eV_range1 = Ts_range1_tau / 11605.0
    
    for i, T_eV in enumerate(Ts_eV_range1):
        try:
            L_abs_Xe = get_absorption_length(str(henke_xe_path), T_eV, warn_coverage=False)
            tau_range1[i] = (D0_INPUT_MM * 1e3) / (L_abs_Xe * 1e6)  # L_ref in μm / L_abs in μm
        except:
            tau_range1[i] = np.nan
    
    dt1 = t_range1[-1] - t_range1[0]
    tau_avg1 = np.trapz(tau_range1, t_range1) / dt1
    
    print(f"\n[WITHOUT EXTRAPOLATION: {t_first_shock*1e9:.2f} to {t_end*1e9:.2f} ns]")
    print(f"  (From first shock data point to last foam expansion point)")
    print(f"  Time-averaged τ = {tau_avg1:.3f}")
    print(f"  τ range: {np.nanmin(tau_range1):.3f} to {np.nanmax(tau_range1):.3f}")
    
    # 2. FROM 0.1 ns to tmax_user (WITH extrapolation)
    t_range2 = np.linspace(T_EXTRAP_START_NS*1e-9, t_end, 500)
    
    # Calculate optical depth for range2
    tau_range2 = np.zeros_like(t_range2)
    
    us_range2_tau = shock_fit["A"] * shock_fit["n"] * np.power(t_range2, shock_fit["n"] - 1.0)
    Ts_range2_tau = Ts_from_us_shocksolver(us_range2_tau, shock_solver, clip_to_range=True)
    Ts_eV_range2 = Ts_range2_tau / 11605.0
    
    for i, T_eV in enumerate(Ts_eV_range2):
        try:
            L_abs_Xe = get_absorption_length(str(henke_xe_path), T_eV, warn_coverage=False)
            tau_range2[i] = (D0_INPUT_MM * 1e3) / (L_abs_Xe * 1e6)  # L_ref in μm / L_abs in μm
        except:
            tau_range2[i] = np.nan
    
    dt2 = t_range2[-1] - t_range2[0]
    tau_avg2 = np.trapz(tau_range2, t_range2) / dt2
    
    print(f"\n[WITH EXTRAPOLATION: {t_range2[0]*1e9:.2f} to {t_end*1e9:.2f} ns]")
    print(f"  (From {T_EXTRAP_START_NS:.2f} ns extrapolation to last foam expansion point)")
    print(f"  Time-averaged τ = {tau_avg2:.3f}")
    print(f"  τ range: {np.nanmin(tau_range2):.3f} to {np.nanmax(tau_range2):.3f}")
    
    print(f"\n[COMPARISON]")
    print(f"  Δτ (with extrap - without) = {(tau_avg2 - tau_avg1):+.3f}")
    print(f"  Relative change: {(tau_avg2 - tau_avg1)/tau_avg1*100:+.1f}%")
    print(f"  Extra time included: {(t_first_shock - T_EXTRAP_START_NS*1e-9)*1e9:.2f} ns")
    
    # Optical thickness classification
    if tau_avg1 > 1 and tau_avg2 > 1:
        print(f"\n  System is OPTICALLY THICK in both cases")
    elif tau_avg1 < 1 and tau_avg2 < 1:
        print(f"\n  System is OPTICALLY THIN in both cases")
    else:
        print(f"\n  System changes from {'THICK' if tau_avg1 > 1 else 'THIN'} (no extrap) to {'THICK' if tau_avg2 > 1 else 'THIN'} (with extrap)")
    
    print(f"\n  Using: L_ref = D_0 = {D0_INPUT_MM*1e3:.1f} µm")
    print(f"  Xenon @ {P_UPSTREAM_MBAR} mbar")
    print(f"{'='*70}\n")
#%%

#%%
    # === F-FACTOR TEMPORAL EVOLUTION PLOT ===
    fig_f, ax_f = plt.subplots(figsize=(8, 5))
    
    # Extract f_factor_t from the initial diagnostics
    f_factor_t_plot = diag_init['f_factor_t']
    
    # Find where data range starts (after extrapolation ends)
    mask_data_only = t >= t_extrap_end_ns * 1e-9
    mask_extrap = t < t_extrap_end_ns * 1e-9
    
    # Plot extrapolation region (dashed line)
    ax_f.plot(t[mask_extrap]*1e9, f_factor_t_plot[mask_extrap], lw=2.5, color='darkorange', 
              linestyle='--', label=f'f(τ) - Extrapolation ({T_EXTRAP_START_NS:.1f}→{t_extrap_end_ns:.1f}ns)')
    
    # Plot data range (solid line)
    ax_f.plot(t[mask_data_only]*1e9, f_factor_t_plot[mask_data_only], lw=2.5, color='darkorange', 
              linestyle='-', label='f(τ) - Data range')
    
    # Add vertical line at transition
    ax_f.axvline(t_extrap_end_ns, color='purple', linestyle=':', linewidth=1.5,
                 alpha=0.7, label=f'First data point ({t_extrap_end_ns:.1f}ns)')
    
    ax_f.set_xlabel('time (ns)', fontsize=11)
    ax_f.set_ylabel('f-factor', fontsize=11)
    ax_f.set_title(f'Temporal Evolution of f-factor - Shot {SHOT} (P={P_UPSTREAM_MBAR} mbar)', 
                   fontsize=12, fontweight='bold')
    ax_f.grid(True, alpha=0.3)
    ax_f.legend(fontsize=8, loc='best')
    ax_f.set_ylim(0, np.max(f_factor_t_plot)*1.1)
    
    # Add statistics text box
    stats_text_f = f"f_mean = {np.nanmean(f_factor_t_plot):.3f}\n"
    stats_text_f += f"f_min = {np.nanmin(f_factor_t_plot):.3f}\n"
    stats_text_f += f"f_max = {np.nanmax(f_factor_t_plot):.3f}\n"
    stats_text_f += f"τ_mean = {np.nanmean(tau_t_plot):.3f}\n"
    stats_text_f += f"L_ref = D_0 = {D0_INPUT_MM*1e3:.1f} µm"
    
    ax_f.text(0.98, 0.98, stats_text_f, transform=ax_f.transAxes,
              fontsize=9, verticalalignment='top', horizontalalignment='right',
              bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
              family='monospace')
    
    plt.tight_layout()
    
    
    # === TIME-AVERAGED F-FACTOR ===
    print(f"\n{'='*70}")
    print(f"TIME-AVERAGED F-FACTOR")
    print(f"{'='*70}")
    
    # 1. FROM FIRST SHOCK DATA POINT to tmax_user (NO extrapolation)
    f_factor_range1 = np.zeros_like(tau_range1)
    for i, tau_val in enumerate(tau_range1):
        if np.isnan(tau_val) or tau_val <= 0:
            f_factor_range1[i] = np.nan
        else:
            try:
                f_factor_range1[i] = calculate_f_factor(tau_val)
            except:
                f_factor_range1[i] = np.nan
    
    f_factor_avg1 = np.trapz(f_factor_range1, t_range1) / dt1
    
    print(f"\n[WITHOUT EXTRAPOLATION: {t_first_shock*1e9:.2f} to {t_end*1e9:.2f} ns]")
    print(f"  (From first shock data point to last foam expansion point)")
    print(f"  Time-averaged f = {f_factor_avg1:.3f}")
    print(f"  f range: {np.nanmin(f_factor_range1):.3f} to {np.nanmax(f_factor_range1):.3f}")
    
    # 2. FROM T_EXTRAP_START_NS to tmax_user (WITH extrapolation)
    f_factor_range2 = np.zeros_like(tau_range2)
    for i, tau_val in enumerate(tau_range2):
        if np.isnan(tau_val) or tau_val <= 0:
            f_factor_range2[i] = np.nan
        else:
            try:
                f_factor_range2[i] = calculate_f_factor(tau_val)
            except:
                f_factor_range2[i] = np.nan
    
    f_factor_avg2 = np.trapz(f_factor_range2, t_range2) / dt2
    
    print(f"\n[WITH EXTRAPOLATION: {t_range2[0]*1e9:.2f} to {t_end*1e9:.2f} ns]")
    print(f"  (From {T_EXTRAP_START_NS:.2f} ns extrapolation to last foam expansion point)")
    print(f"  Time-averaged f = {f_factor_avg2:.3f}")
    print(f"  f range: {np.nanmin(f_factor_range2):.3f} to {np.nanmax(f_factor_range2):.3f}")
    
    print(f"\n[COMPARISON]")
    print(f"  Δf (with extrap - without) = {(f_factor_avg2 - f_factor_avg1):+.3f}")
    print(f"  Relative change: {(f_factor_avg2 - f_factor_avg1)/f_factor_avg1*100:+.1f}%")
    print(f"  Extra time included: {(t_first_shock - T_EXTRAP_START_NS*1e-9)*1e9:.2f} ns")
    
    print(f"\n  Mean τ (no extrap): {tau_avg1:.3f} → f = {f_factor_avg1:.3f}")
    print(f"  Mean τ (with extrap): {tau_avg2:.3f} → f = {f_factor_avg2:.3f}")
    print(f"{'='*70}\n")
#%%
    #%%
    # === FRAC (f-factor) TEMPORAL EVOLUTION PLOT ===
    fig_frac, ax_frac = plt.subplots(figsize=(8, 5))
    
    # Extract frac_t from the initial diagnostics
    frac_t_plot = diag_init['frac_t']
    
    # Find where data range starts (after extrapolation ends)
    mask_data_only = t >= t_extrap_end_ns * 1e-9
    mask_extrap = t < t_extrap_end_ns * 1e-9
    
    # Plot extrapolation region (dashed line)
    ax_frac.plot(t[mask_extrap]*1e9, frac_t_plot[mask_extrap], lw=2.5, color='teal', 
                 linestyle='--', label=f'frac(t) - Extrapolation ({T_EXTRAP_START_NS:.1f}→{t_extrap_end_ns:.1f}ns)')
    
    # Plot data range (solid line)
    ax_frac.plot(t[mask_data_only]*1e9, frac_t_plot[mask_data_only], lw=2.5, color='teal', 
                 linestyle='-', label='frac(t) - Data range')
    
    # Add vertical line at transition
    ax_frac.axvline(t_extrap_end_ns, color='purple', linestyle=':', linewidth=1.5,
                    alpha=0.7, label=f'First data point ({t_extrap_end_ns:.1f}ns)')
    
    ax_frac.set_xlabel('time (ns)', fontsize=11)
    ax_frac.set_ylabel('frac (= f-factor)', fontsize=11)
    ax_frac.set_title(f'Temporal Evolution of frac (NOW USED IN MODEL) - Shot {SHOT} (P={P_UPSTREAM_MBAR} mbar)', 
                      fontsize=12, fontweight='bold')
    ax_frac.grid(True, alpha=0.3)
    ax_frac.legend(fontsize=8, loc='best')
    
    # Add statistics text box
    stats_text_frac = f"frac_mean = {np.nanmean(frac_t_plot):.3f}\n"
    stats_text_frac += f"frac_min = {np.nanmin(frac_t_plot):.3f}\n"
    stats_text_frac += f"frac_max = {np.nanmax(frac_t_plot):.3f}\n"
    stats_text_frac += f"NOW AFFECTS MODEL!"
    
    ax_frac.text(0.98, 0.98, stats_text_frac, transform=ax_frac.transAxes,
                 fontsize=9, verticalalignment='top', horizontalalignment='right',
                 bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8),
                 family='monospace')
    
    plt.tight_layout()
#%%
    # === COMBINED FIGURE: Time-dependent + 6 constant L_car variations + FULLY TIME-DEPENDENT ===
    print(f"\n{'='*70}")
    print(f"GENERATING COMBINED FIGURE (TIME-DEP L_car + TIME-DEP f-factor)")
    print(f"{'='*70}")
    
    # Create figure
    fig_combined, ax_combined = plt.subplots(figsize=(12, 7))
    
    # Plot experimental data
    ax_combined.scatter(t_exp_ns, x_exp_um, marker='o', s=100, color='black',
                        edgecolors='darkgray', linewidths=2.5, alpha=1.0, zorder=10,
                        label='Experiment')
    
    # Define colors for the 6 CONSTANT L_car curves (lighter/transparent)
    colors_const = ['blue', 'cyan', 'green', 'orange', 'purple', 'brown']
    
    # Plot 6 CONSTANT L_car curves (from sensitivity analysis)
    print(f"\nRunning 6 constant L_car models (constant frac)...")
    for idx, (label, Lcar_val) in enumerate(Lcar_values.items()):
        params_const = dict(defaults)
        params_const.update({
            'Lcar': Lcar_val,
            'L_abs': L_abs_fixed,
            'frac': frac_fixed,
        })
        
        t_const, v_const, x_const, _, _, _, _ = precursor_sph_exact(
            **params_const,
            shock_fit=shock_fit,
            tmax_user=tmax_user,
            tmin_user=tmin_user,
            t_shock_data=t_shock_s,
            rho0=rho0_Xe,
            shock_solver=shock_solver,
            return_diagnostics=True,
            check_constraint=False,
            use_time_dependent_Lcar=False,  # CONSTANT L_car
            henke_file_path=henke_file,
            P_upstream_mbar=None  # Don't calculate f(t), use constant frac
        )
        
        # Plot with thinner lines and transparency
        ax_combined.plot(t_const*1e9, x_const*1e6, lw=1.5, color=colors_const[idx],
                         linestyle='--', alpha=0.5,
                         label=f'Const: {label} ({Lcar_val*1e6:.1f}µm)')
    
    # Plot TIME-DEPENDENT L_car curve (constant frac - RED line)
    print(f"\nRunning time-dependent L_car model (constant frac)...")
    params_timedep_lcar = dict(defaults)
    params_timedep_lcar.update({
        'L_abs': L_abs_fixed,
        'frac': frac_fixed,
    })
    
    t_td_lcar, v_td_lcar, x_td_lcar, _, _, _, diag_td_lcar = precursor_sph_exact(
        **params_timedep_lcar,
        shock_fit=shock_fit,
        tmax_user=tmax_user,
        tmin_user=tmin_user,
        t_shock_data=t_shock_s,
        rho0=rho0_Xe,
        shock_solver=shock_solver,
        return_diagnostics=True,
        check_constraint=False,
        use_time_dependent_Lcar=True,  # TIME-DEPENDENT L_car
        henke_file_path=henke_file,
        P_upstream_mbar=None  # Don't calculate f(t), use constant frac
    )
    
    # Plot TIME-DEPENDENT L_car with thick red line
    ax_combined.plot(t_td_lcar*1e9, x_td_lcar*1e6, lw=3.5, color='red',
                     label=f'TIME-DEP L_car(t), const frac: {np.nanmin(diag_td_lcar["Lcar_t"])*1e6:.1f}-{np.nanmax(diag_td_lcar["Lcar_t"])*1e6:.1f}µm',
                     alpha=0.95, zorder=9)
    
    # Plot FULLY TIME-DEPENDENT curve (L_car + f-factor - MAGENTA line)
    print(f"\nRunning FULLY time-dependent model (L_car + f-factor)...")
    params_timedep_full = dict(defaults)
    params_timedep_full.update({
        'L_abs': L_abs_fixed,
        'frac': frac_fixed,  # This will be overridden by f(t)
    })
    
    t_td_full, v_td_full, x_td_full, _, _, _, diag_td_full = precursor_sph_exact(
        **params_timedep_full,
        shock_fit=shock_fit,
        tmax_user=tmax_user,
        tmin_user=tmin_user,
        t_shock_data=t_shock_s,
        rho0=rho0_Xe,
        shock_solver=shock_solver,
        return_diagnostics=True,
        check_constraint=False,
        use_time_dependent_Lcar=True,  # TIME-DEPENDENT L_car
        henke_file_path=henke_file,
        P_upstream_mbar=P_UPSTREAM_MBAR  # Calculate f(t) and use it!
    )
    
    # Plot FULLY TIME-DEPENDENT with thick magenta line
    ax_combined.plot(t_td_full*1e9, x_td_full*1e6, lw=3.5, color='magenta',
                     label=f'FULLY TIME-DEP [L_car(t) + f(t)]: f={np.nanmin(diag_td_full["f_factor_t"]):.2f}-{np.nanmax(diag_td_full["f_factor_t"]):.2f}',
                     alpha=0.95, zorder=10, linestyle='-')
    
    # Add text box with parameters
    param_text_combined = f"FIXED PARAMETERS:\n"
    param_text_combined += f"L_abs = {L_abs_fixed*1e6:.0f} µm\n"
    param_text_combined += f"frac (const models) = {frac_fixed:.3f}\n"
    param_text_combined += f"ρ_foam = {defaults['rho']:.0f} mg/cc\n"
    param_text_combined += f"R_s = {defaults['Rs']*1e6:.0f} µm\n"
    param_text_combined += f"D_0 = {defaults['D0']*1e3:.2f} mm\n\n"
    param_text_combined += f"MAGENTA: f(t) used!"
    
    ax_combined.text(0.02, 0.98, param_text_combined, transform=ax_combined.transAxes,
                     fontsize=9, verticalalignment='top', horizontalalignment='left',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.85),
                     family='monospace')
    
    ax_combined.set_xlabel('t (ns)', fontsize=13)
    ax_combined.set_ylabel('Position (µm)', fontsize=13)
    ax_combined.set_title(f'Shot {SHOT}: Constant vs Time-Dependent Models (P={P_UPSTREAM_MBAR} mbar)', 
                          fontsize=13, fontweight='bold')
    ax_combined.grid(True, alpha=0.3)
    ax_combined.legend(fontsize=8, loc='lower right', ncol=1)
    plt.tight_layout()
    
    print(f"✓ Combined figure created")
    print(f"\n[TIME-DEPENDENT L_car ONLY (constant frac)]")
    print(f"  L_car range: {np.nanmin(diag_td_lcar['Lcar_t'])*1e6:.2f} to {np.nanmax(diag_td_lcar['Lcar_t'])*1e6:.2f} µm")
    print(f"  frac (constant): {frac_fixed:.3f}")
    print(f"  Final position: {x_td_lcar[-1]*1e6:.2f} µm")
    print(f"  Error vs experiment: {(x_td_lcar[-1]*1e6 - x_exp_um[-1]):.2f} µm ({abs(x_td_lcar[-1]*1e6 - x_exp_um[-1])/x_exp_um[-1]*100:.1f}%)")
    
    print(f"\n[FULLY TIME-DEPENDENT (L_car + f-factor)]")
    print(f"  L_car range: {np.nanmin(diag_td_full['Lcar_t'])*1e6:.2f} to {np.nanmax(diag_td_full['Lcar_t'])*1e6:.2f} µm")
    print(f"  f-factor range: {np.nanmin(diag_td_full['f_factor_t']):.3f} to {np.nanmax(diag_td_full['f_factor_t']):.3f}")
    print(f"  f-factor mean: {np.nanmean(diag_td_full['f_factor_t']):.3f}")
    print(f"  Final position: {x_td_full[-1]*1e6:.2f} µm")
    print(f"  Error vs experiment: {(x_td_full[-1]*1e6 - x_exp_um[-1]):.2f} µm ({abs(x_td_full[-1]*1e6 - x_exp_um[-1])/x_exp_um[-1]*100:.1f}%)")
    
    print(f"\n[COMPARISON: TIME-DEP L_car vs FULLY TIME-DEP]")
    print(f"  Δx (final): {(x_td_full[-1] - x_td_lcar[-1])*1e6:+.2f} µm")
    print(f"  Relative difference: {abs(x_td_full[-1] - x_td_lcar[-1])/x_td_lcar[-1]*100:.2f}%")
    
    print(f"\n[CONSTANT L_car MODELS - Final positions]")
    for idx, (label, Lcar_val) in enumerate(Lcar_values.items()):
        # Quick recalculation just for final position
        params_check = dict(defaults)
        params_check.update({'Lcar': Lcar_val, 'L_abs': L_abs_fixed, 'frac': frac_fixed})
        t_c, _, x_c, _, _, _, _ = precursor_sph_exact(
            **params_check, shock_fit=shock_fit, tmax_user=tmax_user, tmin_user=tmin_user,
            t_shock_data=t_shock_s, rho0=rho0_Xe, shock_solver=shock_solver,
            return_diagnostics=True, check_constraint=False,
            use_time_dependent_Lcar=False, henke_file_path=henke_file,
            P_upstream_mbar=None
        )
        error = x_c[-1]*1e6 - x_exp_um[-1]
        print(f"  {label:25s} (L_car={Lcar_val*1e6:6.1f}µm): {x_c[-1]*1e6:7.2f} µm (Δ={error:+6.2f}µm)")
    
    print(f"{'='*70}\n")
    
    plt.show()
    #%%
    # === SAVE OPTICAL DEPTH DATA ===
    print(f"\n{'='*70}")
    print(f"SAVING OPTICAL DEPTH DATA")
    print(f"{'='*70}")
    
    import json
    from datetime import datetime
    
    # Create output directory
    output_base = Path(r"C:\Users\oportus.d\Documents\Experiments\GEKKO2022_choc_rad\optical_depth")
    output_base.mkdir(parents=True, exist_ok=True)
    
    # Create filename with all relevant parameters
    filename_base = f"optical_depth_shot{SHOT}_P{P_UPSTREAM_MBAR}mbar_D0_{D0_INPUT_MM*1000:.0f}um_Tstart{T_EXTRAP_START_NS*1000:.0f}ps"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 1. SAVE NUMPY ARRAYS (.npz format - best for numerical data)
    npz_file = output_base / f"{filename_base}.npz"
    
    np.savez(
        npz_file,
        # Time arrays
        t_ns=t * 1e9,
        t_s=t,
        
        # Optical depth data
        tau_t=tau_t_plot,
        tau_avg_no_extrap=tau_avg1,
        tau_avg_with_extrap=tau_avg2,
        
        # F-factor data
        f_factor_t=f_factor_t_plot,
        f_factor_avg_no_extrap=f_factor_avg1,
        f_factor_avg_with_extrap=f_factor_avg2,
        
        # Frac data (NOW TIME-DEPENDENT!)
        frac_t=diag_init['frac_t'],  # ← ADD THIS
        
        # Temperature data
        Ts_eV=Ts_eV_t,  # Shock temperature in eV
        Ts_K=Ts_t,  # Shock temperature in Kelvin
        
        # Velocity data
        us_km_s=us_km_s,  # Shock velocity in km/s
        us_m_s=us_t,  # Shock velocity in m/s
        
        # Absorption lengths
        L_abs_Xe_um=tau_t_plot * 0 + (D0_INPUT_MM * 1e3) / tau_t_plot,  # Xenon absorption length in microns
        L_car_CH_um=L_abs_t_um,  # Foam (CH) absorption length in microns
        
        # Experimental data
        t_exp_ns=t_exp_ns,
        x_exp_um=x_exp_um,
        
        # Masks for extrapolation regions
        mask_data_only=mask_data_only,
        mask_extrap=mask_extrap,
        
        # Time-averaged arrays
        tau_range1=tau_range1,  # Optical depth array without extrapolation
        tau_range2=tau_range2,  # Optical depth array with extrapolation
        t_range1_ns=t_range1 * 1e9,
        t_range2_ns=t_range2 * 1e9
    )
    
    print(f"✓ Saved numerical data: {npz_file.name}")
    
    # 2. SAVE METADATA AND PARAMETERS (JSON format - human readable)
    json_file = output_base / f"{filename_base}_metadata.json"
    
    metadata = {
        "experiment_info": {
            "shot": int(SHOT),
            "pressure_mbar": float(P_UPSTREAM_MBAR),
            "temperature_upstream_K": float(T_UPSTREAM_K),
            "Z_upstream": int(Z_UPSTREAM),
            "shock_data_source": shock_data_source
        },
        
        "optical_depth_parameters": {
            "D0_mm": float(D0_INPUT_MM),
            "D0_um": float(D0_INPUT_MM * 1e3),
            "L_ref_um": float(D0_INPUT_MM * 1e3),
            "L_ref_equals_D0": True,
            "henke_xe_file": henke_xe_filename,
            "henke_ch_file": str(henke_file.name)
        },
        
        "time_parameters": {
            "t_min_ns": float(np.nanmin(t) * 1e9),
            "t_max_ns": float(np.nanmax(t) * 1e9),
            "n_points": int(len(t)),
            "t_extrap_start_ns": float(T_EXTRAP_START_NS),
            "t_extrap_end_ns": float(t_extrap_end_ns),
            "t_first_shock_ns": float(t_first_shock * 1e9)
        },
        
        "optical_depth_statistics": {
            "tau_mean": float(np.nanmean(tau_t_plot)),
            "tau_min": float(np.nanmin(tau_t_plot)),
            "tau_max": float(np.nanmax(tau_t_plot)),
            "tau_std": float(np.nanstd(tau_t_plot)),
            
            "tau_avg_no_extrap": float(tau_avg1),
            "tau_avg_with_extrap": float(tau_avg2),
            "tau_delta": float(tau_avg2 - tau_avg1),
            "tau_relative_change_percent": float((tau_avg2 - tau_avg1) / tau_avg1 * 100),
            
            "optically_thick": bool(np.nanmean(tau_t_plot) > 1)
        },
        
        "shock_fit_parameters": {
            "x0_mm": float(shock_fit['x0'] * 1e3),
            "A": float(shock_fit['A']),
            "n": float(shock_fit['n']),
            "sse": float(shock_fit['sse']),
            "x0_fixed": X0_SHOCK_FIT is not None
        },
        
        "foam_parameters": {
            "rho_foam_mg_cc": float(defaults['rho']),
            "Rs_um": float(defaults['Rs'] * 1e6),
            "L_abs_xenon_um": float(defaults['L_abs'] * 1e6),
            "frac": float(defaults['frac'])
        },
        
        "file_info": {
            "creation_date": timestamp,
            "python_script": "streak_foam_expansion_v4_ts_of_us.py_cc_v9.py",
            "data_file": npz_file.name,
            "units": {
                "time": "seconds and nanoseconds",
                "temperature": "eV and Kelvin",
                "velocity": "m/s and km/s",
                "length": "meters and microns",
                "optical_depth": "dimensionless"
            }
        }
    }
    
    with open(json_file, 'w') as f:
        json.dump(metadata, f, indent=4)
    
    print(f"✓ Saved metadata: {json_file.name}")
    
    # 3. SAVE SUMMARY TEXT FILE (human-readable summary)
    txt_file = output_base / f"{filename_base}_summary.txt"
    
    with open(txt_file, 'w', encoding='utf-8') as f:  # ← ADD encoding='utf-8'
        f.write("="*70 + "\n")
        f.write(f"OPTICAL DEPTH ANALYSIS - SHOT {SHOT}\n")
        f.write("="*70 + "\n\n")
        
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("EXPERIMENTAL CONDITIONS:\n")
        f.write(f"  Shot number: {SHOT}\n")
        f.write(f"  Pressure: {P_UPSTREAM_MBAR} mbar\n")
        f.write(f"  Upstream temperature: {T_UPSTREAM_K} K\n")
        f.write(f"  Shock data source: {shock_data_source}\n\n")
        
        f.write("OPTICAL DEPTH PARAMETERS:\n")
        f.write(f"  D_0 (detector position): {D0_INPUT_MM:.3f} mm = {D0_INPUT_MM*1e3:.1f} µm\n")
        f.write(f"  L_ref (reference length): {D0_INPUT_MM*1e3:.1f} µm (= D_0)\n")
        f.write(f"  Xenon file: {henke_xe_filename}\n")
        f.write(f"  Foam file: {henke_file.name}\n\n")
        
        f.write("TIME RANGE:\n")
        f.write(f"  Simulation: {np.nanmin(t)*1e9:.2f} to {np.nanmax(t)*1e9:.2f} ns\n")
        f.write(f"  Extrapolation starts: {T_EXTRAP_START_NS:.2f} ns\n")
        f.write(f"  First shock data: {t_extrap_end_ns:.2f} ns\n\n")
        
        f.write("OPTICAL DEPTH STATISTICS:\n")
        f.write(f"  Mean τ: {np.nanmean(tau_t_plot):.3f}\n")
        f.write(f"  Min τ: {np.nanmin(tau_t_plot):.3f}\n")
        f.write(f"  Max τ: {np.nanmax(tau_t_plot):.3f}\n")
        f.write(f"  Std τ: {np.nanstd(tau_t_plot):.3f}\n")
        f.write(f"  System is: {'OPTICALLY THICK' if np.nanmean(tau_t_plot) > 1 else 'OPTICALLY THIN'}\n\n")
        
        f.write("TIME-AVERAGED OPTICAL DEPTH:\n")
        f.write(f"  Without extrapolation: {tau_avg1:.3f}\n")
        f.write(f"  With extrapolation: {tau_avg2:.3f}\n")
        f.write(f"  Difference: {tau_avg2 - tau_avg1:+.3f} ({(tau_avg2 - tau_avg1)/tau_avg1*100:+.1f}%)\n\n")
        
        f.write("SHOCK FIT PARAMETERS:\n")
        f.write(f"  x(t) = x0 + A*t^n\n")
        f.write(f"  x0 = {shock_fit['x0']*1e3:.4f} mm\n")
        f.write(f"  A = {shock_fit['A']:.6e}\n")
        f.write(f"  n = {shock_fit['n']:.4f}\n")
        f.write(f"  SSE = {shock_fit['sse']:.6e}\n\n")
        
        f.write("="*70 + "\n")
    
    print(f"✓ Saved summary: {txt_file.name}")
    
    # 4. CREATE A README FILE (if it doesn't exist)
    readme_file = output_base / "README.txt"
    
    if not readme_file.exists():
        with open(readme_file, 'w', encoding='utf-8') as f:  # ← ADD encoding='utf-8'
            f.write("OPTICAL DEPTH DATA - FILE FORMAT GUIDE\n")
            f.write("="*70 + "\n\n")
            
            f.write("FILE NAMING CONVENTION:\n")
            f.write("  optical_depth_shot{N}_P{X}mbar_D0_{Y}um_Tstart{Z}ps\n")
            f.write("  where:\n")
            f.write("    N = shot number\n")
            f.write("    X = pressure in mbar\n")
            f.write("    Y = D0 position in microns\n")
            f.write("    Z = extrapolation start time in picoseconds\n\n")
            
            f.write("FILE TYPES:\n")
            f.write("  .npz - NumPy arrays (use np.load() to read)\n")
            f.write("  _metadata.json - Parameters and metadata (JSON format)\n")
            f.write("  _summary.txt - Human-readable summary\n\n")
            
            f.write("LOADING DATA IN PYTHON:\n")
            f.write("  import numpy as np\n")
            f.write("  import json\n\n")
            f.write("  # Load arrays\n")
            f.write("  data = np.load('optical_depth_shot3_P33mbar_D0_2500um_Tstart600ps.npz')\n")
            f.write("  t = data['t_ns']  # Time in ns\n")
            f.write("  tau = data['tau_t']  # Optical depth\n\n")
            f.write("  # Load metadata\n")
            f.write("  with open('optical_depth_shot3_P33mbar_D0_2500um_Tstart600ps_metadata.json') as f:\n")
            f.write("      meta = json.load(f)\n")
            f.write("  pressure = meta['experiment_info']['pressure_mbar']\n\n")
        
        print(f"✓ Created README: {readme_file.name}")
    
    print(f"\n{'='*70}")
    print(f"DATA SAVED SUCCESSFULLY")
    print(f"{'='*70}")
    print(f"Location: {output_base}")
    print(f"Base filename: {filename_base}")
    print(f"Files created:")
    print(f"  - {filename_base}.npz (numerical data)")
    print(f"  - {filename_base}_metadata.json (parameters)")
    print(f"  - {filename_base}_summary.txt (summary)")
    print(f"{'='*70}\n")
    #%%

#%%END