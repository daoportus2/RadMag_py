================================================================================
RADIATIVE PRECURSOR MODEL - COMPREHENSIVE README
================================================================================
Version: v10.2
Date: February 2026
Code: streak_foam_Expansion_v4_Ts_of_us_py_cc_v10_2.py

================================================================================
TABLE OF CONTENTS
================================================================================
1. Overview
2. Physical Model
3. Required External Dependencies
4. User-Configurable Parameters
5. Input Data Files
6. Code Structure & Workflow
7. Output Files & Figures
8. Key Physics Components
9. Time-Dependent Features
10. Troubleshooting & Common Issues
11. Example Usage

================================================================================
1. OVERVIEW
================================================================================

This code models the radiative precursor ahead of a shock wave propagating 
through a low-density foam. The shock is driven into a Xenon gas-filled 
chamber, and X-ray radiation from the shock heats the foam ahead of it, 
causing expansion that can be measured experimentally.

KEY FEATURES:
- Time-dependent shock motion: x_shock(t) = x0 + A*t^n
- Self-consistent shock temperature from shock solver
- Time-dependent absorption length L_car(t) from Planck mean opacity
- Time-dependent f-factor for radiative transfer efficiency
- Optical depth calculation for Xenon atmosphere
- Constraint monitoring: ensures D_0 > x_shock(t) at all times
- Interactive sliders for parameter exploration
- Comprehensive data export (NPZ, JSON, TXT formats)

EXPERIMENTAL CONTEXT:
- GEKKO XII laser facility (2022 campaign)
- Radiative shock experiments in Xenon-filled chambers
- CH foam targets (60 mg/cc density)
- Streak camera diagnostics for foam expansion
- SOP1D or streak camera for shock position tracking

================================================================================
2. PHYSICAL MODEL
================================================================================

GOVERNING EQUATIONS:

1. SHOCK MOTION (Power-law fit):
   x_shock(t) = x0 + A * t^n
   u_shock(t) = A * n * t^(n-1)

2. SHOCK TEMPERATURE (from Rankine-Hugoniot):
   T_shock(t) = ShockSolver(u_shock(t))
   Computed using pre-calculated shock tables

3. RADIATIVE FLUX:
   φ_rad(t) = σ * T_shock(t)^4 * intgeom(t)
   
   where intgeom(t) = frac(t) * (geometry integral)
   
   Geometry integral accounts for:
   - Spherical shock geometry
   - Distance from shock to foam (D_0 - x_shock(t))
   - Absorption in Xenon atmosphere

4. PRECURSOR VELOCITY:
   v_precursor(t) = sqrt(v_thermal^2 + v_rad^2)
   
   where:
   v_thermal = sqrt(γRT_0/M)  [sound speed in foam]
   v_rad^2 = (2/3) * E_rad(t) / μ(t)
   μ(t) = ρ_foam * L_car(t)  [radiation mean free path]

5. TIME-DEPENDENT ABSORPTION LENGTH:
   L_car(t) = f(T_shock(t))  [from Henke tables]
   Uses Planck mean opacity for CH foam

6. OPTICAL DEPTH (for Xenon):
   τ(t) = L_ref / L_abs_Xenon(T_shock(t))
   L_ref = D_0 (detector-to-shock distance)

7. F-FACTOR (flux limiter):
   f(τ) = 1 + e^(-τ)(τ - 1) - τ² ∫[τ to ∞] (e^(-t)/t) dt
   
   Physical meaning:
   - τ << 1 (optically thin): f → 1 (free streaming)
   - τ >> 1 (optically thick): f → 0 (diffusion limit)

TIME-DEPENDENT CHAIN:
T_shock(t) → τ(t) → f(t) → intgeom(t) → φ_rad(t) → v_precursor(t) → x_precursor(t)

================================================================================
3. REQUIRED EXTERNAL DEPENDENCIES
================================================================================

STANDARD PYTHON LIBRARIES:
- numpy              (array operations)
- matplotlib         (plotting)
- pandas             (data loading)
- scipy              (integration, optimization)
- pathlib            (file path handling)
- json               (metadata export)
- datetime           (timestamps)

CUSTOM MODULES (MUST BE INSTALLED):

1. ShockSolver
   Location: C:\Users\oportus.d\Documents\RadMag_model\Radiative_codes\RH_fractions_RadMag
   Purpose: Computes post-shock temperature from shock velocity
   Function: ShockSolver(u_shock) → T_shock
   Format: Pre-computed lookup tables (.pkl files)
   Naming: solver_Z{Z}_P{P}mbar_T{T}K_v{vmin}-{vmax}kms.pkl
   
   Example: solver_Z54_P16mbar_T300K_v10-50kms.pkl
            (Xenon, Z=54, 16 mbar, 300K upstream, 10-50 km/s range)

2. get_absorption_length (Henke tables)
   Location: C:\Users\oportus.d\Documents\RadMag_model\opacities
   File: Henke_absorption_function.py
   Purpose: Returns Planck mean absorption length for given temperature
   Function: get_absorption_length(filepath, T_eV, warn_coverage=False) → L_abs
   
   Input files:
   - henke_abs_length_CH_60_mg_cc_up_to_1000eV.txt  (foam, CH)
   - henke_abs_length_Xe_{P}mbar_up_to_1000eV.txt   (Xenon atmosphere)
   
   Format: Two-column ASCII (Temperature[eV], Absorption_length[m])

3. calculate_f_factor (flux limiter)
   Location: C:\Users\oportus.d\Documents\RadMag_model\opacities
   File: f_function.py
   Purpose: Computes radiative flux correction factor from optical depth
   Function: calculate_f_factor(tau) → f
   
   Implementation: Numerical integration of exponential integral
   Formula: f(τ) = 1 + e^(-τ)(τ - 1) - τ² * E₁(τ)

DIRECTORY STRUCTURE REQUIRED:
RadMag_model/
├── Radiative_codes/
│   └── RH_fractions_RadMag/
│       └── shock_solver.py
│       └── solver_*.pkl files
├── opacities/
│   ├── Henke_absorption_function.py
│   ├── f_function.py
│   ├── henke_abs_length_CH_60_mg_cc_up_to_1000eV.txt
│   └── henke_abs_length_Xe_{P}mbar_up_to_1000eV.txt
└── Ratios/
    └── shock_solvers/
        └── hydro/
            └── solver_*.pkl files

================================================================================
4. USER-CONFIGURABLE PARAMETERS
================================================================================

AT THE TOP OF THE CODE (lines 50-75):

SHOT = 12
   Shot number from GEKKO XII campaign
   Available: 3, 4, 5, 6, 7, 8, 10, 11, 12

T_UPSTREAM_K = 300
   Upstream temperature (Kelvin)
   Default: 300K (room temperature)

T_EXTRAP_START_NS = 0.6
   Start time for early-time extrapolation (nanoseconds)
   Used to extend shock fit before first data point
   Default: 0.6 ns

X0_SHOCK_FIT = None
   Initial shock position (millimeters)
   None = fit automatically from data
   Example: X0_SHOCK_FIT = -1.5  (fixes x0 to -1.5 mm)

D0_INPUT_MM = 3.0
   Detector position / Integration domain limit (millimeters)
   CRITICAL PARAMETER: Must satisfy D_0 > max(x_shock(t))
   Recommended: D_0 > max(x_shock) + 0.2 mm margin

P_UPSTREAM_MBAR
   Xenon gas pressure (millibar)
   Auto-set based on shot number:
   - Shots 3, 8, 11: 33 mbar
   - Shots 4, 5, 6: 100 mbar
   - Shot 7: 150 mbar
   - Shot 10: 66 mbar
   - Shot 12: 16 mbar

Z_UPSTREAM = 54
   Atomic number of upstream gas (Xenon)

UPDATE_INFO = False
   Print detailed diagnostic information
   True: Verbose output for debugging
   False: Minimal output (faster)

DEFAULT MODEL PARAMETERS (line 625):
   gamma = 5/3          Adiabatic index
   T0 = 300.0           Initial foam temperature (K)
   M = 27e-3            Foam molecular weight (kg/mol, CH)
   sigma = 5.67e-8      Stefan-Boltzmann constant
   R = 8.31             Gas constant
   npts = 400           Number of time points
   rho = 60             Foam density (mg/cc)
   Lcar = 1e-6          Initial absorption length (ignored if time-dependent)
   Rs = 500e-6          Shock radius (meters)
   Ts = 30.0*11605.0    Shock temperature (K, if solver not used)
   L_abs = 450e-6       Xenon absorption length (meters)
   frac = 0.67          Flux factor (ignored if using f(t))
   nptsangle = 200      Angular integration points
   nptsz = 200          Axial integration points

PRESSURE-DEPENDENT PARAMETERS (automatically set):
   P = 16 mbar:   L_abs = 165 µm,  frac = 0.318
   P = 33 mbar:   L_abs = 232 µm,  frac = 0.515
   P = 66 mbar:   L_abs = 451 µm,  frac = 0.73
   P = 100 mbar:  L_abs = 855 µm,  frac = 0.844
   P = 150 mbar:  L_abs = 969 µm,  frac = 0.928

================================================================================
5. INPUT DATA FILES
================================================================================

REQUIRED DATA FILES:

1. FOAM EXPANSION DATA (streak camera)
   Location: C:\Users\oportus.d\Documents\Experiments\GEKKO2022_choc_rad\foam_pos_streak\
   Filename: shot{N}.xlsx
   Format: Excel file with columns:
   - time_ns: Time in nanoseconds
   - position_um: Foam position in microns
   
   Purpose: Experimental precursor position for comparison

2. SHOCK POSITION DATA (SOP1D or streak)
   Primary: C:\Users\oportus.d\Documents\Experiments\GEKKO2022_choc_rad\foam_pos_spo1d\
   Fallback: C:\Users\oportus.d\Documents\Experiments\GEKKO2022_choc_rad\foam_pos_streak\
   Filename: shot{N}_pos_shock.xlsx
   Format: Excel file with columns:
   - time_ns: Time in nanoseconds
   - position_um: Shock position in microns
   
   Purpose: Shock trajectory for power-law fit

DATA WORKFLOW:
1. Load foam expansion data
2. Load shock position data (SOP1D preferred, streak fallback)
3. Trim shock data to foam time range
4. Fit shock trajectory: x(t) = x0 + A*t^n
5. Extrapolate shock to early times (from T_EXTRAP_START_NS)
6. Use shock fit to compute u_shock(t) and T_shock(t)

================================================================================
6. CODE STRUCTURE & WORKFLOW
================================================================================

MAIN SECTIONS:

1. IMPORTS & SETUP (lines 1-100)
   - Import libraries
   - Set up paths to external modules
   - Define experimental parameters

2. HELPER FUNCTIONS (lines 100-350)
   - xenon_density(): Compute Xenon density from pressure
   - fit_powerlaw_reduced(): Fit shock trajectory
   - load_shock_solver(): Load pre-computed shock tables
   - Ts_from_us_shocksolver(): Get T_shock from u_shock
   - compute_intgeom_optimized(): Geometry integral calculation

3. CORE MODEL FUNCTION (lines 350-600)
   def precursor_sph_exact():
      Main physics solver
      
      INPUTS:
      - Shock fit parameters (x0, A, n)
      - Material properties (γ, T0, M, ρ)
      - Geometry (Rs, D0)
      - Radiation parameters (L_abs, frac)
      - Grid resolution (npts, nptsangle, nptsz)
      
      WORKFLOW:
      a) Create time array
      b) Calculate shock position and velocity
      c) Check D_0 - x_shock(t) > 0 constraint
      d) Compute shock temperature from solver
      e) Calculate time-dependent L_car(t)
      f) Calculate optical depth τ(t)
      g) Calculate f-factor f(τ(t))
      h) Compute geometry integral with f(t)
      i) Calculate radiative flux φ(t)
      j) Integrate to get energy deposition
      k) Compute precursor velocity and position
      
      OUTPUTS:
      - t: Time array
      - v_prec: Precursor velocity
      - x_prec: Precursor position
      - x_shock: Shock position
      - us: Shock velocity
      - Ts_t: Shock temperature
      - diagnostics: Dictionary with detailed physics

4. MAIN EXECUTION (lines 600-2000)
   - Load shock solver
   - Load experimental data
   - Fit shock trajectory
   - Create diagnostic figures
   - Run model with sliders
   - Generate sensitivity analysis
   - Export data

EXECUTION FLOW:
main
├── Load data
├── Fit shock → (x0, A, n)
├── Initial calculation → precursor_sph_exact()
├── Interactive plot with sliders
├── Diagnostic figures:
│   ├── Shock velocity & temperature
│   ├── L_car(t) evolution
│   ├── Optical depth τ(t)
│   ├── F-factor f(t)
│   └── Combined comparison plots
└── Export data (NPZ, JSON, TXT)

================================================================================
7. OUTPUT FILES & FIGURES
================================================================================

INTERACTIVE PLOTS (generated during execution):

1. Shock Position Plot
   - Experimental data (gray/blue points)
   - Power-law fit (red line)
   - Early-time extrapolation (orange dashed)
   - Vertical lines marking time regions

2. Main Model Plot (with sliders)
   - Left panel: Precursor position vs time
     * Experiment (green circles)
     * Model (red line)
   - Right panel: Constraint monitor
     * D_0 - x_shock(t) vs time
     * Warning zones (yellow, red)
   - Bottom: Interactive sliders
     * ρ_foam, L_abs, L_car, Rs, D_0, frac
     * Reset and Save buttons

3. Shock Diagnostics
   - Top: u_shock(t) with extrapolation
   - Bottom: T_shock(t) with extrapolation
   - Distinguishes data range vs extrapolation

4. L_car(t) Plots (3 figures)
   - Temporal evolution: L_car vs time
   - L_car vs shock temperature
   - L_car vs shock velocity

5. Optical Depth τ(t)
   - Temporal evolution with extrapolation
   - Shaded regions: thin (τ<1) vs thick (τ>1)
   - Statistics box

6. F-factor f(t)
   - Temporal evolution with extrapolation
   - Statistics box

7. Frac(t) Plot
   - Shows time-dependent frac = f(τ(t))
   - Highlights that it's now used in model

8. Sensitivity Analysis Plots
   - Constant L_car sensitivity (6 curves)
   - Time-dependent L_car comparison
   - Combined plot: constant vs time-dependent

9. Final Comparison Plot
   - Experiment (black circles)
   - 6 constant L_car models (dashed, transparent)
   - Time-dep L_car only (red, thick)
   - Fully time-dep (L_car + f) (magenta, thick)

EXPORTED DATA FILES:

Location: C:\Users\oportus.d\Documents\Experiments\GEKKO2022_choc_rad\optical_depth\

Filename pattern:
optical_depth_shot{N}_P{P}mbar_D0_{D0}um_Tstart{T}ps.*

File types:

1. NPZ FILE (.npz)
   NumPy binary archive with arrays:
   
   Time arrays:
   - t_ns, t_s
   
   Optical depth:
   - tau_t (time-dependent)
   - tau_avg_no_extrap, tau_avg_with_extrap
   - tau_range1, tau_range2
   
   F-factor:
   - f_factor_t (time-dependent)
   - f_factor_avg_no_extrap, f_factor_avg_with_extrap
   
   Frac (NOW TIME-DEPENDENT):
   - frac_t (= f_factor_t when P_upstream provided)
   
   Temperature:
   - Ts_eV, Ts_K
   
   Velocity:
   - us_km_s, us_m_s
   
   Absorption:
   - L_abs_Xe_um (Xenon)
   - L_car_CH_um (foam)
   
   Experimental:
   - t_exp_ns, x_exp_um
   
   Masks:
   - mask_data_only, mask_extrap
   
   Loading example:
   >>> import numpy as np
   >>> data = np.load('optical_depth_shot12_P16mbar_D0_3000um_Tstart600ps.npz')
   >>> tau = data['tau_t']
   >>> t_ns = data['t_ns']

2. JSON FILE (_metadata.json)
   Human-readable metadata:
   
   - experiment_info: shot, pressure, temperature, Z, source
   - optical_depth_parameters: D0, L_ref, Henke files
   - time_parameters: ranges, extrapolation times
   - optical_depth_statistics: mean, min, max, averages
   - shock_fit_parameters: x0, A, n, SSE
   - foam_parameters: density, radius, L_abs, frac
   - file_info: creation date, script name, units
   
   Loading example:
   >>> import json
   >>> with open('..._metadata.json') as f:
   >>>     meta = json.load(f)
   >>> pressure = meta['experiment_info']['pressure_mbar']

3. TXT FILE (_summary.txt)
   Human-readable summary:
   
   - Experimental conditions
   - Optical depth parameters
   - Time range information
   - Statistics (mean, min, max τ)
   - Time-averaged values
   - Shock fit parameters

4. README.txt (auto-created on first export)
   Guide to file formats and usage

================================================================================
8. KEY PHYSICS COMPONENTS
================================================================================

GEOMETRY INTEGRAL:

The core of the radiative transfer calculation:

intgeom(t) = (frac(t) / π) * ∫∫ [Rs * sin(θ) / r²] * exp(-opacity * r) dθ dz

where:
- Integration domain: θ ∈ [0, 2π], z ∈ [0, D_0 - x_shock(t)]
- r(z,θ) = sqrt(Rs² + z² - 2*Rs*z*cos(θ))  [distance from shock to point]
- opacity = 1/L_abs  [Xenon absorption coefficient]
- frac(t) = f(τ(t))  [time-dependent flux limiter]

CONSTRAINT MONITORING:

The code enforces D_0 > x_shock(t) at all times:

- If violated: ERROR message, sets intgeom = 0
- If close (<100 µm): WARNING message
- Slider limits prevent constraint violation
- Constraint monitor plot shows safety margin

This is CRITICAL because:
- When D_0 → x_shock(t), the integration domain vanishes
- Physically: shock has reached the foam, model breaks down
- Numerically: integration becomes ill-defined

SHOCK FIT:

Power-law fit to shock position:
x(t) = x0 + A * t^n

Fitting procedure:
1. Grid search over n ∈ [0.3, 0.8]
2. Linear regression for x0 and A at each n
3. Refinement with scipy.optimize
4. Optional: fix x0 (set X0_SHOCK_FIT)

Quality metrics:
- SSE (sum of squared errors)
- Visual inspection of fit

Physical meaning:
- n ≈ 0.5: Blast wave (energy-conserving)
- n ≈ 0.6-0.7: Radiative shock
- n < 0.5: Decelerating shock

EARLY-TIME EXTRAPOLATION:

Extends shock fit from T_EXTRAP_START_NS to first data point:

Purpose:
- Capture high-temperature early phase
- More accurate time-averaging
- Better constraint on f-factor

Risks:
- Extrapolation may not be physical
- Uncertainties grow at early times
- Compare results with/without extrapolation

================================================================================
9. TIME-DEPENDENT FEATURES
================================================================================

EVOLUTION OF TIME-DEPENDENT PHYSICS:

Version History:
v1-v5: Constant L_car, constant frac
v6-v8: Time-dependent L_car(T_shock)
v9-v10: Time-dependent f-factor, frac(t) = f(τ(t))

CURRENT MODEL (v10):

All time-dependent quantities:
1. x_shock(t), u_shock(t)  [from fit]
2. T_shock(t)  [from shock solver]
3. L_car(t)  [from Henke tables, CH foam]
4. τ(t)  [from Henke tables, Xenon]
5. f(t)  [from f-factor formula]
6. μ(t) = ρ * L_car(t)  [radiation mean free path]
7. intgeom(t)  [geometry integral with f(t)]
8. φ_rad(t)  [radiative flux]
9. E_rad(t)  [integrated energy]
10. v_prec(t)  [precursor velocity]
11. x_prec(t)  [precursor position]

CONSTANT PARAMETERS:
- L_abs (Xenon absorption, sets opacity)
- Material properties (ρ, γ, M)
- Geometry (Rs, D_0)

COMPARISON MODES:

The code can run in different modes for comparison:

1. Fully constant:
   use_time_dependent_Lcar = False
   P_upstream_mbar = None
   → Constant L_car, constant frac

2. Time-dependent L_car only:
   use_time_dependent_Lcar = True
   P_upstream_mbar = None
   → L_car(t), constant frac

3. Fully time-dependent (DEFAULT):
   use_time_dependent_Lcar = True
   P_upstream_mbar = P_UPSTREAM_MBAR
   → L_car(t), frac(t) = f(τ(t))

PHYSICAL SIGNIFICANCE:

Time-dependent f-factor captures:
- Cooling of shock → higher optical depth
- Transition from optically thin to thick
- Feedback between radiation and dynamics
- Self-consistent energy transport

Typical behavior:
- Early times: High T_shock → low τ → f ≈ 1 → strong radiation
- Late times: Lower T_shock → higher τ → f < 1 → reduced radiation

================================================================================
10. TROUBLESHOOTING & COMMON ISSUES
================================================================================

PROBLEM: "No solver found matching pattern"
CAUSE: Missing shock solver file
SOLUTION:
- Check BASE_SOLVER_DIR path is correct
- Verify solver file exists for your P, T, Z
- File naming: solver_Z{Z}_P{P}mbar_T{T}K_v{vmin}-{vmax}kms.pkl
- Generate solver if missing using ShockSolver tools

PROBLEM: "FileNotFoundError: henke_abs_length_Xe_*"
CAUSE: Missing Henke opacity file for your pressure
SOLUTION:
- Check HENKE_PATH is correct
- Required files:
  * henke_abs_length_CH_60_mg_cc_up_to_1000eV.txt
  * henke_abs_length_Xe_{P}mbar_up_to_1000eV.txt
- Generate Henke file if missing using opacity tools

PROBLEM: "CONSTRAINT VIOLATED: D_0 - x_shock(t) ≤ 0"
CAUSE: Shock has reached or passed D_0
SOLUTION:
- Increase D0_INPUT_MM at top of code
- Recommended: D_0 > max(x_shock) + 0.2 mm
- Check initial constraint check printout for recommended value

PROBLEM: Model gives zero or very small precursor expansion
CAUSE: Radiation contribution negligible
SOLUTION:
- Check UPDATE_INFO = True to see diagnostics
- Look for "v_rad contribution < 1% of thermal"
- Possible fixes:
  * Increase simulation time (tmax_user)
  * Decrease L_abs (more Xenon absorption)
  * Increase shock temperature (check shock fit)
  * Decrease foam density (ρ)

PROBLEM: Extrapolation gives unrealistic early-time behavior
CAUSE: Power-law fit not valid at very early times
SOLUTION:
- Adjust T_EXTRAP_START_NS (try 0.5-1.0 ns)
- Check shock fit quality (SSE, visual inspection)
- Compare results with/without extrapolation
- Consider fixing x0 manually (X0_SHOCK_FIT)

PROBLEM: f-factor is NaN or gives errors
CAUSE: Invalid optical depth values
SOLUTION:
- Check that P_upstream_mbar is set correctly
- Verify Henke Xenon file exists
- Check that τ(t) > 0 (D_0 should equal L_ref)
- Inspect tau_t array for NaN values

PROBLEM: Code is very slow
CAUSE: High integration resolution
SOLUTION:
- Decrease npts (try 200-400)
- Decrease nptsangle, nptsz (try 100-200)
- Set UPDATE_INFO = False
- Use constant L_car and frac for quick tests

PROBLEM: "cannot unpack non-iterable NoneType object"
CAUSE: precursor_sph_exact returned None
SOLUTION:
- Check all return statements are at function level (not indented)
- Verify no early exit paths in the function
- Enable UPDATE_INFO to see where it fails

================================================================================
11. EXAMPLE USAGE
================================================================================

BASIC USAGE:

1. Set shot number and parameters:
   SHOT = 12
   D0_INPUT_MM = 3.0
   T_EXTRAP_START_NS = 0.6

2. Run the code:
   python streak_foam_Expansion_v4_Ts_of_us_py_cc_v10_2.py

3. Interact with sliders to explore parameter space

4. Check output files in:
   C:\Users\oportus.d\Documents\Experiments\GEKKO2022_choc_rad\optical_depth\

ADVANCED USAGE - PARAMETER SWEEP:

# Modify the main block to run multiple D0 values:
for D0_mm in [2.5, 3.0, 3.5, 4.0]:
    defaults['D0'] = D0_mm * 1e-3
    
    t, v, x, xs, us, Ts, diag = precursor_sph_exact(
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
        P_upstream_mbar=P_UPSTREAM_MBAR
    )
    
    # Save results
    np.save(f'x_prec_D0_{D0_mm}mm.npy', x)

READING EXPORTED DATA:

import numpy as np
import json

# Load arrays
data = np.load('optical_depth_shot12_P16mbar_D0_3000um_Tstart600ps.npz')

# Extract quantities
t_ns = data['t_ns']
tau = data['tau_t']
f_factor = data['f_factor_t']
T_eV = data['Ts_eV']

# Load metadata
with open('optical_depth_shot12_P16mbar_D0_3000um_Tstart600ps_metadata.json') as f:
    meta = json.load(f)

pressure = meta['experiment_info']['pressure_mbar']
tau_mean = meta['optical_depth_statistics']['tau_mean']

# Plot
import matplotlib.pyplot as plt
plt.plot(t_ns, tau, label=f'τ(t), P={pressure} mbar')
plt.axhline(1, color='red', linestyle='--', label='Optically thick/thin')
plt.xlabel('Time (ns)')
plt.ylabel('Optical Depth τ')
plt.legend()
plt.show()

COMPARING MODELS:

# Run three models for comparison
models = {}

# 1. Constant everything
models['constant'] = precursor_sph_exact(
    **defaults, shock_fit=shock_fit, ...,
    use_time_dependent_Lcar=False,
    P_upstream_mbar=None
)

# 2. Time-dependent L_car only
models['Lcar_only'] = precursor_sph_exact(
    **defaults, shock_fit=shock_fit, ...,
    use_time_dependent_Lcar=True,
    P_upstream_mbar=None
)

# 3. Fully time-dependent
models['full_timedep'] = precursor_sph_exact(
    **defaults, shock_fit=shock_fit, ...,
    use_time_dependent_Lcar=True,
    P_upstream_mbar=P_UPSTREAM_MBAR
)

# Compare final positions
for name, (t, v, x, *_) in models.items():
    print(f"{name}: x_final = {x[-1]*1e6:.2f} µm")

================================================================================
REFERENCES & CITATIONS
================================================================================

Physics basis:
- Radiative shocks: Mihalas & Mihalas, "Foundations of Radiation Hydrodynamics"
- F-factor formulation: Levermore & Pomraning (1981), Astrophys. J. 248:321
- Planck mean opacities: Henke et al. (1993), At. Data Nucl. Data Tables 54:181

Experimental campaign:
- GEKKO XII laser facility, Osaka University
- Radiative shock experiments in Xe-filled chambers
- CH foam targets, streak camera diagnostics

Code development:
- D.Oportus, Ecole Polytechnique (2026)
- RadMag collaboration

================================================================================
UPDATES & VERSION HISTORY
================================================================================

v10.2 (Feb 2026):
- Optimized geometry integral calculation
- Vectorized velocity and f-factor calculations
- Improved documentation

v10.0 (Feb 2026):
- Added time-dependent f-factor: frac(t) = f(τ(t))
- f-factor now used in geometry integral
- Comprehensive data export (NPZ, JSON, TXT)

v9.0 (Feb 2026):
- Added optical depth calculation τ(t)
- Time-averaged analysis with/without extrapolation
- Fixed hardcoded time values

v8.0 (Jan 2026):
- Time-dependent L_car(t) from Henke tables
- Replaced constant mu with mu(t) = ρ * L_car(t)

v7.0 (Jan 2026):
- Added constraint monitoring (D_0 - x_shock > 0)
- Visual constraint indicator
- Early-time extrapolation

v6.0 (Dec 2025):
- Shock temperature from ShockSolver
- Power-law shock fit with optional fixed x0

v1-v5:
- Initial development
- Constant parameters

================================================================================
CONTACT & SUPPORT
================================================================================

For questions, bug reports, or feature requests:
- D.Oportus: diego.oportus@polytechnique.edu

Code repository:
- [Add if available]

Documentation:
- This README file
- Inline code comments
- Skill files in /mnt/skills/

================================================================================
END OF README
================================================================================
