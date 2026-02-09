================================================================================
RADIATIVE-MHD SHOCK JUMP CONDITIONS SOLVER - COMPREHENSIVE README
================================================================================
Version: v13 (Gamma Model with Optimizations)
Date: February 2026
Code: TF_model_functions_expand_cc_diff_v13_gamma_model.py

================================================================================
TABLE OF CONTENTS
================================================================================
1. Overview
2. Physical Model & Jump Conditions
3. Required External Dependencies
4. User-Configurable Parameters
5. Code Structure & Workflow
6. Solver Strategies & Optimizations
7. Output Files & Data Structure
8. Theory Models Explained
9. Conservation Checks
10. Usage Examples
11. Troubleshooting & Common Issues
12. Performance Notes

================================================================================
1. OVERVIEW
================================================================================

This code solves the Rankine-Hugoniot jump conditions for BOTH hydrodynamic 
and magnetohydrodynamic (MHD) radiative shocks. It computes downstream 
(post-shock) conditions given upstream (pre-shock) conditions and shock velocity.

APPLICATIONS:
- Radiative shocks in high-energy-density physics experiments
- Astrophysical shock modeling (supernova remnants, stellar winds)
- Laser-driven shock experiments (Xenon, Argon, other gases)
- Laboratory astrophysics

KEY FEATURES:
- Handles BOTH B0 = 0 (hydro) and B0 > 0 (MHD) cases
- Time-dependent ionization states (Thomas-Fermi model)
- Radiation pressure and radiative energy transport
- Multiple theory models for comparison
- Adaptive velocity grid with refinement zones
- Optimized solvers (~2x faster than previous versions)
- Automatic shock solver generation for downstream use
- Comprehensive conservation checks

PHYSICS INCLUDED:
✓ Mass conservation (ρ₀u₀ = ρ₁u₁)
✓ Momentum conservation (ram + thermal + radiation + magnetic)
✓ Energy conservation (kinetic + internal + radiation + magnetic + ionization)
✓ Magnetic flux conservation (for MHD)
✓ Non-ideal MHD with magnetic diffusion
✓ Radiation diffusion (upstream and downstream)
✓ Ionization energy losses

================================================================================
2. PHYSICAL MODEL & JUMP CONDITIONS
================================================================================

UPSTREAM CONDITIONS (subscript 0):
- ρ₀: Mass density
- u₀: Shock velocity (varied in the code)
- T₀: Temperature
- P₀: Pressure
- B₀: Magnetic field
- Z_d0: Ionization state

DOWNSTREAM CONDITIONS (subscript 1):
- ρ₁, u₁, T₁, B₁, Z_d1: Solved from jump conditions

CONSERVATION EQUATIONS:

1. MASS CONSERVATION:
   ρ₀u₀ = ρ₁u₁

2. MOMENTUM CONSERVATION:
   ρ₀u₀² + P_th0 + P_rad0 + P_mag0 = ρ₁u₁² + P_th1 + P_rad1 + P_mag1
   
   where:
   P_th = ρkT(1+Z_d)/(Am_p)     [Thermal pressure]
   P_rad = 4σT⁴/(3c)            [Radiation pressure]
   P_mag = B²/(2μ₀)              [Magnetic pressure]

3. ENERGY CONSERVATION:
   E_upstream + E_ion0 = E_downstream + E_ion1 + D₀
   
   where:
   E_kinetic = (1/2)ρu³         [Kinetic energy flux]
   E_internal = uP_th/(γ-1)     [Internal energy flux]
   E_radFlux = u(4σT⁴/3c + 4σT⁴/c)  [Radiative flux]
   E_radSource = σT⁴            [Radiative source]
   E_mag = uB²/μ₀               [Magnetic energy flux]
   E_ion = Flux_ion(u,ρ,T,Z)    [Ionization energy]
   D₀ = u₀B₁²/(μ₀R)             [Magnetic diffusion]

MAGNETIC FIELD EQUATION (NON-IDEAL MHD):
   B₁ = (u₀B₀)/(u₁ - u₀/R)
   
   where R = magnetic Reynolds number

SPECIAL CASES:

A) HYDRODYNAMIC (B₀ = 0):
   - All magnetic terms = 0
   - P_mag = 0, E_mag = 0, D₀ = 0
   - Reduces to standard radiative shock equations
   - R → ∞ (no magnetic diffusion)

B) IDEAL MHD (R → ∞):
   - No magnetic diffusion: D₀ = 0
   - B₁ = (u₀/u₁)B₀  [Magnetic flux conservation]

C) NON-IDEAL MHD (finite R):
   - Includes magnetic diffusion
   - B₁ > B₀ (field compression + diffusion)

IONIZATION MODEL:
Uses Thomas-Fermi (TF) model via degio(ρ,T,Z):
- Computes average ionization state Z_d
- Accounts for ionization energy in energy balance
- Uses Flux_ion(u,ρ,T,Z) for ionization flux

EQUATION OF STATE:
Option 1: γ = 5/3 (ideal gas, default)
Option 2: γ(ρ,T) from Cox model (set Gamma_model = True)

================================================================================
3. REQUIRED EXTERNAL DEPENDENCIES
================================================================================

STANDARD PYTHON LIBRARIES:
- numpy               (array operations)
- scipy               (root finding, constants)
- matplotlib          (plotting)
- periodictable       (atomic data)
- functools           (caching)
- json                (data export)
- datetime            (timestamps)
- tqdm (optional)     (progress bars)

CUSTOM MODULES (MUST BE INSTALLED):

1. TF_model_functions
   Location: C:\Users\oportus.d\Documents\RadMag_model\Radiative_codes\
   File: TF_model_functions.py
   
   Functions used:
   
   a) densidad(P_mbar, T_K, Z) → ρ
      Purpose: Compute gas density from pressure and temperature
      Input: Pressure [mbar], Temperature [K], Atomic number
      Output: Density [kg/m³]
      
   b) degio(ρ, T, Z) → Z_d
      Purpose: Thomas-Fermi ionization state
      Input: Density [kg/m³], Temperature [K], Atomic number
      Output: Average ionization state (0 to Z)
      Example: For Xenon at 100 mbar, 10 eV: Z_d ≈ 5-10
      
   c) Flux_ion(u, ρ, T, Z) → E_ion
      Purpose: Ionization energy flux
      Input: Velocity [m/s], Density [kg/m³], Temperature [K], Z
      Output: Energy flux [W/m²] from ionization
      
   d) gamma_xe_cox(ρ, T, flag) → γ
      Purpose: Temperature-dependent adiabatic index
      Input: Density [kg/m³], Temperature [K], Boolean flag
      Output: γ (ratio of specific heats)
      Note: Only used if Gamma_model = True

2. shock_solver (for output)
   Location: Same as TF_model_functions
   File: shock_solver.py
   
   Purpose: Save computed solutions as callable function
   Usage: 
   >>> from shock_solver import ShockSolver
   >>> solver = ShockSolver.load('solver_Z54_P200mbar_T300K_v30-200kms.pkl')
   >>> result = solver(75e3)  # Get solution at 75 km/s
   >>> T1_eV = result['T1_eV']

DIRECTORY STRUCTURE REQUIRED:
RadMag_model/
├── Radiative_codes/
│   ├── TF_model_functions.py
│   └── shock_solver.py
└── Ratios/
    └── shock_solvers/
        ├── hydro/
        │   └── solver_*.pkl files
        └── mhd/
            └── B{B0}_R{R}/
                └── solver_*.pkl files

================================================================================
4. USER-CONFIGURABLE PARAMETERS
================================================================================

AT THE TOP OF THE CODE (lines 85-115):

==== MAIN PARAMETERS ====

B0 = 0  # Magnetic field strength (Tesla)
   - B0 = 0: Pure hydrodynamic mode
   - B0 > 0: MHD mode
   - Typical values: 0-50 T for lab experiments
   - Important: Sets IS_HYDRO flag automatically

R = 5  # Magnetic Reynolds number
   - Dimensionless parameter: R = u₀L/η
   - R → ∞: Ideal MHD (no diffusion)
   - R ~ 1-10: Non-ideal MHD (typical for lab plasmas)
   - Ignored if B0 = 0

T_0 = 300  # Upstream temperature (Kelvin)
   - Initial gas temperature before shock
   - Typical: 300 K (room temperature)

Z = 54  # Atomic number
   - 18: Argon
   - 26: Iron
   - 54: Xenon (most common)

P0 = 200  # Upstream pressure (millibar)
   - Sets initial density via densidad(P0, T_0, Z)
   - Typical range: 10-500 mbar

v_min = 30   # Minimum shock velocity (km/s)
v_max = 200  # Maximum shock velocity (km/s)
   - Define velocity scan range
   - Must satisfy: v > fast magnetosonic speed
   - Typical range: 30-500 km/s

Zbar_qf = 10  # Typical ionization for warm models
   - Used in quasi-flat (qf) theory corrections
   - Affects warm ideal MHD theory
   - Typical: 5-15 for Xenon

==== PHYSICAL FLAGS ====

UPSTREAM_OPTICALLY_THICK = False
   - True: Include upstream radiation terms
   - False: Neglect upstream radiation (cold upstream)
   - Default: False (common assumption)

STRICT_PHYSICAL = True
   - True: Enforce strict physical constraints
   - False: Accept borderline solutions
   - Recommended: True

Gamma_model = False
   - True: Use γ(ρ,T) from Cox model
   - False: Use constant γ = 5/3
   - Default: False (simpler, faster)

==== GRID CONFIGURATION ====

POINTS_KMS = 3  # Points per km/s in base grid
   - Higher = finer resolution, slower
   - Typical: 2-5

USE_ADAPTIVE_GRID = True
   - True: Refine grid in transition zones
   - False: Uniform grid
   - Recommended: True for accuracy

REFINEMENT_FACTOR = 4
   - Multiplier for points in refinement zones
   - Higher = better resolution in critical regions

MANUAL_REFINEMENT_ZONES = [(55.5e3, 56.5e3)]
   - List of (v_start, v_end) in m/s
   - Manually specify regions needing refinement
   - Example: Ionization transition zones

==== SOLVER OPTIONS ====

SAVE_MODEL = True
   - True: Save shock solver to disk
   - False: Only compute, don't save
   - Saves to shock_solvers/hydro/ or shock_solvers/mhd/

LOAD_ONLY = False  # (in later section)
   - True: Load existing solver instead of computing
   - False: Compute new solution
   - Useful for quick plotting/analysis

==== NUMERICAL TOLERANCES ====

REL_U_MARGIN_HI = 1e-3   # Relative tolerance on u₁/u₀
REL_U_MARGIN_LO = 5e-4   # Lower bound margin
ABS_T_MARGIN = 1.0       # Absolute temperature margin (K)
B_FRAC_MARGIN = 1e-12    # Magnetic field fraction margin

HIGH_VEL_THRESHOLD = 300e3  # Threshold for adaptive tolerances (m/s)
   - Above this velocity, tolerances are relaxed
   - Helps convergence at extreme conditions

================================================================================
5. CODE STRUCTURE & WORKFLOW
================================================================================

MAIN EXECUTION FLOW:

1. SETUP & INITIALIZATION (lines 1-215)
   ├── Import dependencies
   ├── Set upstream parameters (B0, R, T_0, P0, Z)
   ├── Calculate derived quantities (ρ₀, Z_d0, c_f0, v_A0)
   ├── Create velocity grid (adaptive or uniform)
   └── Print configuration summary

2. PHYSICS FUNCTIONS (lines 216-595)
   ├── gamma_state(): Equation of state
   ├── alfven_speed(), sound_speed(), fast_speed()
   ├── B1_finite(): Magnetic field jump
   ├── momentum_terms(): All pressure components
   ├── energy_down_terms_scalar(): Downstream energy
   ├── energy_up_terms(): Upstream energy
   └── Physical constraint checkers

3. THEORY MODELS (lines 596-850)
   ├── theory_downstream(): Cold ideal MHD
   ├── theory_downstream_nonideal(): Cold non-ideal MHD
   ├── qf_corrected_downstream(): Warm ideal MHD
   ├── alpha_warm_optionA_correction(): Warm non-ideal MHD
   └── T1_from_r_th_R_warm(): Temperature from compression

4. CORE SOLVER (lines 851-1117)
   ├── solve_T1_from_momentum(): T₁ from momentum equation
   ├── compute_energy_residual(): Energy balance residual
   ├── solve_one_improved(): Main MHD solver with smart guess
   ├── solve_one_hydro(): Specialized hydro solver
   └── solve_with_strategies(): Multi-strategy dispatcher

5. MAIN SOLVER LOOP (lines 1118-1187)
   ├── Initialize solution arrays
   ├── Loop over velocity grid
   ├── Call solve_with_strategies() for each u₀
   ├── Track solution history for continuation
   ├── Count strategy success rates
   └── Report completion statistics

6. POST-PROCESSING (lines 1188-1700)
   ├── Compute ionization states Z_d1(ρ₁,T₁)
   ├── Build conservation terms (momentum, energy)
   ├── Calculate compression ratios
   ├── Compute all theory curves
   └── Check conservation errors

7. PLOTTING (lines 1701-2200)
   ├── Main solution plots (T₁, u₁, ρ₁, B₁ vs u₀)
   ├── Theory comparison plots
   ├── Conservation check plots
   ├── Component breakdown plots
   └── Save all figures

8. DATA EXPORT (lines 2100-2288)
   ├── Save NPZ file with all arrays
   ├── Save JSON metadata
   └── Create ShockSolver object

9. SOLVER CREATION (lines 2289-2384)
   ├── Create ShockSolver instance
   ├── Organize by mode (hydro/mhd)
   ├── Save to disk with metadata
   └── Test solver functionality

WORKFLOW DIAGRAM:

User sets parameters (B0, R, P0, T_0, Z, v_range)
         ↓
Initialize: ρ₀, Z_d0, c_f0, v_A0
         ↓
Create velocity grid (adaptive)
         ↓
[MAIN LOOP] For each u₀:
    ├→ Try hydro solver (if B0=0)
    ├→ Try improved solver with smart guess
    ├→ Fallback: solver without continuation
    └→ Store: u₁, T₁, ρ₁, B₁
         ↓
Compute ionization states Z_d1
         ↓
Build conservation arrays
         ↓
Compare with theory models
         ↓
Generate plots
         ↓
Save data (NPZ, JSON)
         ↓
Create & save ShockSolver

================================================================================
6. SOLVER STRATEGIES & OPTIMIZATIONS
================================================================================

PERFORMANCE IMPROVEMENTS:

1. CACHED IONIZATION STATES (20% speedup)
   - Uses @lru_cache decorator
   - Caches degio() calls (expensive TF model)
   - Rounds inputs for cache efficiency
   - Cache size: 10,000 entries

2. THEORY PRECOMPUTATION (25% speedup)
   - All theory models computed once before main loop
   - Used for smart initial guesses
   - Reduces redundant calculations

3. SMART INITIAL GUESS (15% speedup)
   - Uses previous solution + theory as starting point
   - Extrapolation when velocity step is small
   - Drastically reduces solver iterations

4. VECTORIZED OPERATIONS (10% speedup)
   - Mass operations on arrays where possible
   - Efficient NumPy broadcasting
   - Reduces Python loop overhead

5. ADAPTIVE TOLERANCES (10% speedup)
   - Relaxed tolerances at high velocities
   - Prevents unnecessary iterations
   - Maintains accuracy where needed

6. ADAPTIVE GRID REFINEMENT
   - Dense points only where needed
   - Coarse grid elsewhere
   - Reduces total points by ~30% while improving accuracy

TOTAL SPEEDUP: ~2x faster than original version

SOLVER STRATEGIES (in order of priority):

Strategy 1: HYDRO SOLVER (B0 = 0 only)
   - Specialized for hydrodynamic case
   - Log-spaced grid for better low-u₁ coverage
   - Fastest, most reliable for B0=0

Strategy 2: SMART IMPROVED SOLVER
   - Uses previous solution for continuation
   - Smart initial guess from theory + extrapolation
   - Adaptive grid around guess
   - Most successful for MHD cases

Strategy 3: NO CONTINUATION
   - Restart solver without previous solution
   - Broader search
   - Fallback when continuation fails

Strategy 4: FAILED
   - No strategy succeeded
   - Solution marked as NaN
   - Typically <5% of points

BRACKETING & ROOT FINDING:

The code uses Brent's method (scipy.optimize.root_scalar):
1. Evaluate energy residual on grid
2. Find sign changes (brackets)
3. Prioritize bracket containing guess
4. Solve with tight tolerances (xtol=1e-12, rtol=1e-12)
5. Verify physical constraints

PHYSICAL CONSTRAINTS CHECKED:

✓ u₁ < u₀ (compression)
✓ u₁ > u₀/R (diffusion limit)
✓ T₁ > T₀ + margin (heating)
✓ B₁ ≥ B₀ (field compression)
✓ All quantities finite (no NaN)
✓ Monotonic trends (T₁ increases with u₀)

================================================================================
7. OUTPUT FILES & DATA STRUCTURE
================================================================================

SAVED FILES:

Location: C:\Users\oportus.d\Documents\RadMag_model\Ratios\

1. NPZ FILE (NumPy binary archive)
   Filename: RJ_Z{Z}_P{P0}mbar_T{T0}K_B{B0}T_R{R}.npz
   
   Contains all arrays:
   
   Velocity grid:
   - vit: Shock velocity array [m/s]
   
   Solutions:
   - u1_sol: Downstream velocity [m/s]
   - T1_sol: Downstream temperature [K]
   - rho1_sol: Downstream density [kg/m³]
   - B1_sol: Downstream magnetic field [T]
   
   Theory models:
   - u1_th, rho1_th, B1_th, T1_th: Cold ideal MHD
   - u1_R, rho1_R, B1_R, T1_th_R: Cold non-ideal MHD
   - u1_qf, rho1_qf, B1_qf, T1_qf: Warm ideal MHD
   - r_th_R_warm, T1_th_R_warm: Warm non-ideal MHD
   
   Conservation arrays:
   - mom_up_frac: Upstream momentum components (fractions)
   - mom_dn_frac: Downstream momentum components
   - ene_up_frac: Upstream energy components
   - ene_dn_frac: Downstream energy components
   - mom_tot_up, mom_tot_dn: Total momentum
   - ene_tot_up, ene_tot_dn: Total energy
   - mass_up, mass_dn: Mass flux
   - flux_up, flux_dn: Total flux
   - D0_arr: Magnetic diffusion
   
   Compression ratios:
   - r_num: Numerical compression ratio ρ₁/ρ₀
   - r_th: Theory compression ratio
   
   Metadata:
   - meta: Dictionary with parameters

2. JSON FILE (Human-readable metadata)
   Filename: RJ_Z{Z}_P{P0}mbar_T{T0}K_B{B0}T_R{R}_meta.json
   
   Contains:
   - Upstream parameters (B0, T0, P0, Z, R, ρ0, Z_d0)
   - Velocity range and grid size
   - Solver statistics (success rate, strategy breakdown)
   - Physical modes (IS_HYDRO, Gamma_model, etc.)
   - Creation timestamp

3. SHOCK SOLVER (Pickle file)
   Location: shock_solvers/hydro/ or shock_solvers/mhd/B{B0}_R{R}/
   Filename: solver_Z{Z}_P{P0}mbar_T{T0}K_v{vmin}-{vmax}kms.pkl
   
   Callable object for downstream use:
   >>> solver = ShockSolver.load('solver_Z54_P200mbar_T300K_v30-200kms.pkl')
   >>> result = solver(75e3)
   
   Returns dictionary:
   - u1: Downstream velocity
   - T1: Downstream temperature [K]
   - T1_eV: Downstream temperature [eV]
   - rho1: Downstream density
   - B1: Downstream magnetic field
   - r: Compression ratio
   - u0_range: Valid velocity range
   - n_points: Number of grid points

4. METADATA TEXT FILE
   Location: Same as shock solver
   Filename: solver_Z{Z}_P{P0}mbar_T{T0}K_v{vmin}-{vmax}kms.txt
   
   Human-readable summary of solver properties

5. FIGURES (PNG files, optional)
   Saved if SAVEFIG = True
   Naming: RJ_*_figure{N}.png

LOADING SAVED DATA:

import numpy as np
import json

# Load arrays
data = np.load('RJ_Z54_P200mbar_T300K_B0T_R5.npz')
vit = data['vit']
T1_sol = data['T1_sol']
u1_sol = data['u1_sol']

# Load metadata
with open('RJ_Z54_P200mbar_T300K_B0T_R5_meta.json') as f:
    meta = json.load(f)
    
B0 = meta['B0_T']
success_rate = meta['success_rate']

# Load solver
from shock_solver import ShockSolver
solver = ShockSolver.load('solver_Z54_P200mbar_T300K_v30-200kms.pkl')
result = solver(100e3)  # Get solution at 100 km/s

================================================================================
8. THEORY MODELS EXPLAINED
================================================================================

The code computes multiple analytical/semi-analytical theory models for 
comparison with numerical solutions:

1. COLD IDEAL MHD (theory_downstream)
   Assumptions:
   - Upstream: Cold (no thermal pressure)
   - Ideal MHD (R → ∞, no diffusion)
   - No radiation
   
   Compression ratio (Alfvén Mach number M = u₀/v_A):
   r = 4M²/(1 + √(1 + 8M²))
   
   For B0=0 (hydro):
   r = (γ+1)/(γ-1) = 4  (for γ=5/3)
   
   Use: Baseline comparison

2. COLD NON-IDEAL MHD (theory_downstream_nonideal)
   Assumptions:
   - Cold upstream
   - Finite R (magnetic diffusion)
   - Radiation included in energy
   
   Compression ratio:
   α = 1/[(1/R) + (1/(4k²))((1+√(1+8k³M²))/M²)]
   where k = 1 - 1/R
   
   Magnetic field:
   B₁ = B₀α/(1 - α/R)  (includes diffusion)
   
   Use: Better match to experiments with diffusion

3. WARM IDEAL MHD (qf_corrected_downstream)
   Assumptions:
   - Warm upstream (thermal pressure included)
   - Ideal MHD (R → ∞)
   - Quasi-flat (qf) correction
   
   Fast magnetosonic speed: c_f = √(v_A² + c_s²)
   
   Correction factor:
   C = 1 - (1/√2)M_f(1 + 2Π_r0)T_rad/T_u
   
   Use: When upstream is not cold (T₀ significant)

4. WARM NON-IDEAL MHD (alpha_warm_optionA_correction)
   Assumptions:
   - Warm upstream
   - Finite R
   - Full radiation treatment
   
   Two-step process:
   a) Get cold non-ideal α₀
   b) Apply warm correction
   
   Use: Most complete theory (closest to full solution)

WHEN TO USE EACH THEORY:

- Cold ideal: Quick estimates, high Mach numbers
- Cold non-ideal: Laboratory plasmas with diffusion
- Warm ideal: Astrophysical shocks, high-temperature upstream
- Warm non-ideal: Most realistic for lab experiments

COMPARISON IN PLOTS:

Plots typically show:
- Numerical solution (solid line)
- Cold ideal theory (dashed)
- Cold non-ideal theory (dotted)
- Warm corrections (when applicable)

Deviations indicate:
- Ionization effects
- Radiation transport complexity
- Non-equilibrium processes

================================================================================
9. CONSERVATION CHECKS
================================================================================

The code performs detailed conservation checks:

MASS CONSERVATION:
Error = |ρ₀u₀ - ρ₁u₁| / (ρ₀u₀)
Should be: < 1e-10 (machine precision)

MOMENTUM CONSERVATION:
Error = |(P_tot_up - P_tot_dn)| / P_tot_up

Components tracked:
- Ram pressure: ρu²
- Thermal pressure: ρkT(1+Z_d)/(Am_p)
- Radiation pressure: 4σT⁴/(3c)
- Magnetic pressure: B²/(2μ₀)

Typical errors: < 1e-6 (excellent)

ENERGY CONSERVATION:
Error = |(E_tot_up - E_tot_dn - D₀)| / E_tot_up

Components tracked:
Upstream:
- Kinetic: (1/2)ρ₀u₀³
- Internal: u₀P_th0/(γ₀-1)
- Radiation flux: u₀(4σT₀⁴/3c + 4σT₀⁴/c)
- Magnetic: u₀B₀²/μ₀

Downstream:
- Same components at conditions 1
- Plus ionization flux: Flux_ion(u₁,ρ₁,T₁,Z)
- Minus diffusion: D₀ = u₀B₁²/(μ₀R)

Typical errors: 0.01-10% (ionization flux uncertainty)

PLOTS GENERATED:

1. Conservation Error vs Velocity
   Shows momentum and energy errors

2. Component Fractions
   Pie charts or stacked plots showing relative contributions

3. Residual Trends
   How errors vary with shock strength

INTERPRETING ERRORS:

Good conservation:
- Mass error < 1e-8
- Momentum error < 1e-5
- Energy error < 0.05 (5%)

Poor conservation indicates:
- Solver convergence issues
- Physical model limitations
- Ionization flux uncertainties

================================================================================
10. USAGE EXAMPLES
================================================================================

EXAMPLE 1: HYDRODYNAMIC SHOCK IN XENON

# Set parameters
B0 = 0          # Hydro mode
R = 5           # Ignored for B0=0
T_0 = 300       # Room temperature
Z = 54          # Xenon
P0 = 100        # 100 mbar
v_min = 30      # 30 km/s
v_max = 200     # 200 km/s

# Run code
# Output: shock_solvers/hydro/solver_Z54_P100mbar_T300K_v30-200kms.pkl

# Load and use
from shock_solver import ShockSolver
solver = ShockSolver.load('shock_solvers/hydro/solver_Z54_P100mbar_T300K_v30-200kms.pkl')

# Query at specific velocity
result = solver(75e3)  # 75 km/s
print(f"T1 = {result['T1_eV']:.2f} eV")
print(f"Compression ratio = {result['r']:.2f}")

EXAMPLE 2: MHD SHOCK WITH MAGNETIC FIELD

# Set parameters
B0 = 21         # 21 Tesla
R = 5           # Magnetic Reynolds number
T_0 = 300
Z = 54
P0 = 200
v_min = 50
v_max = 150

# Run code
# Output: shock_solvers/mhd/B21_R5/solver_Z54_P200mbar_T300K_v50-150kms.pkl

# Load
solver = ShockSolver.load('shock_solvers/mhd/B21_R5/solver_Z54_P200mbar_T300K_v50-150kms.pkl')
result = solver(100e3)
print(f"B1 = {result['B1']:.1f} T")

EXAMPLE 3: PARAMETER SWEEP

import numpy as np

pressures = [50, 100, 200, 400]
results = {}

for P in pressures:
    P0 = P
    # ... (run solver)
    
    # Save results
    results[P] = {
        'vit': vit,
        'T1': T1_sol,
        'r': r_num
    }
    
# Compare
import matplotlib.pyplot as plt
for P in pressures:
    plt.plot(results[P]['vit']/1e3, results[P]['T1']/11605, label=f'{P} mbar')
plt.xlabel('Velocity (km/s)')
plt.ylabel('T1 (eV)')
plt.legend()

EXAMPLE 4: QUICK LOAD FOR ANALYSIS

# Set LOAD_ONLY = True in code
LOAD_ONLY = True
RESULTS_FILE = 'RJ_Z54_P200mbar_T300K_B0T_R5.npz'

# Run code → skips solver, loads data, generates plots

EXAMPLE 5: CUSTOM REFINEMENT ZONES

# For Xenon ionization transition around 55 km/s
MANUAL_REFINEMENT_ZONES = [(50e3, 60e3), (80e3, 90e3)]
REFINEMENT_FACTOR = 5

# Creates dense grid in these regions
# Captures sharp transitions accurately

================================================================================
11. TROUBLESHOOTING & COMMON ISSUES
================================================================================

PROBLEM: "ModuleNotFoundError: No module named 'TF_model_functions'"
CAUSE: TF_model_functions.py not in path
SOLUTION:
- Check TF_DIR path is correct
- Verify TF_model_functions.py exists
- Add directory to sys.path manually if needed

PROBLEM: "Solver success rate very low (<50%)"
CAUSE: Physical parameters inconsistent
SOLUTION:
- Check v_min > fast magnetosonic speed c_f
- For MHD: Ensure u₀ > v_A (Alfvén speed)
- Try increasing v_min
- Reduce STRICT_PHYSICAL temporarily for diagnosis

PROBLEM: "Most points use 'failed' strategy"
CAUSE: No valid brackets found
SOLUTION:
- Increase grid resolution (POINTS_KMS)
- Expand u1_bounds tolerances
- Check if B0 and R are physically reasonable
- Try USE_ADAPTIVE_GRID = True

PROBLEM: "Energy conservation errors >10%"
CAUSE: Ionization flux uncertainty or solver tolerance
SOLUTION:
- Check Flux_ion() function is working
- Increase solver tolerance (reduce xtol, rtol)
- Verify degio() returns reasonable Z_d values
- Consider if ionization model is appropriate

PROBLEM: "Solver very slow (>1 hour)"
CAUSE: Too many grid points or tight tolerances
SOLUTION:
- Reduce POINTS_KMS (try 2)
- Use adaptive grid with careful refinement zones
- Increase tolerances slightly
- Install tqdm for progress monitoring
- Check if caching is working (@lru_cache)

PROBLEM: "B1 values unrealistic or negative"
CAUSE: Diffusion term too large or R too small
SOLUTION:
- Check R > 1 (R < 1 is unphysical for lab plasmas)
- Verify B0 is reasonable (typically <100 T for lab)
- Check if u₁ > u₀/R constraint is satisfied

PROBLEM: "Temperature jumps or discontinuities"
CAUSE: Ionization transitions or solver switching
SOLUTION:
- Use adaptive grid with refinement near transitions
- Enable STRICT_PHYSICAL checks
- Increase REFINEMENT_FACTOR
- Smooth using interpolation for plotting

PROBLEM: "ShockSolver save fails"
CAUSE: Directory doesn't exist or permissions
SOLUTION:
- Check PathSaveFig exists
- Create shock_solvers directory manually
- Verify write permissions
- Use os.makedirs(..., exist_ok=True)

PROBLEM: "Hydro mode gives different results than B0→0 limit"
CAUSE: Different solver strategies or tolerances
SOLUTION:
- This is expected - specialized hydro solver is optimized
- Results should agree within ~1%
- Use IS_HYDRO check to verify mode

================================================================================
12. PERFORMANCE NOTES
================================================================================

TYPICAL EXECUTION TIMES (on modern CPU):

Configuration:
- Uniform grid: 500 points
- Velocity range: 30-200 km/s
- Element: Xenon (Z=54)

Hydro mode (B0=0):
- ~30-60 seconds
- Hydro solver is very efficient

MHD mode (B0>0):
- ~2-5 minutes without optimizations
- ~1-2 minutes with optimizations (v13)
- Depends on success rate

Adaptive grid (1000+ points):
- ~5-10 minutes (MHD)
- Longer if many refinement zones

OPTIMIZATION RECOMMENDATIONS:

For fastest results:
1. Use POINTS_KMS = 2
2. Set USE_ADAPTIVE_GRID = False
3. Reduce velocity range
4. Install tqdm for progress monitoring

For best accuracy:
1. Use POINTS_KMS = 4-5
2. Set USE_ADAPTIVE_GRID = True
3. Define MANUAL_REFINEMENT_ZONES carefully
4. Use REFINEMENT_FACTOR = 4-6

For production runs:
1. POINTS_KMS = 3
2. USE_ADAPTIVE_GRID = True
3. SAVE_MODEL = True
4. Check conservation errors

MEMORY USAGE:

Typical: ~100-500 MB
Peak: ~1 GB for very dense grids
Arrays are float64 (8 bytes per element)

CACHING EFFICIENCY:

The @lru_cache decorator on _safe_Zd_cached provides:
- ~20% overall speedup
- ~100x speedup for repeated (ρ,T) queries
- Cache hit rate: typically 80-95%
- Memory overhead: ~10 MB for 10,000 entries

To monitor cache:
>>> print(_safe_Zd_cached.cache_info())
CacheInfo(hits=8542, misses=458, maxsize=10000, currsize=458)

PARALLEL PROCESSING:

Current code is single-threaded.
For parameter sweeps, run multiple instances:
- Different P0 values in parallel
- Different B0 values in parallel
- Each writes to different output file

================================================================================
REFERENCES & CITATIONS
================================================================================

Physics & Theory:
- Rankine-Hugoniot conditions: Landau & Lifshitz, "Fluid Mechanics"
- Radiative shocks: Mihalas & Mihalas, "Foundations of Radiation Hydrodynamics"
- MHD shocks: Priest, "Solar Magnetohydrodynamics"
- Non-ideal MHD: Chevalier & Imamura (1982), ApJ 261:543

Ionization Model:
- Thomas-Fermi model: More (1985), Adv. Atom. Molec. Phys. 21:305
- Implementation: degio() function in TF_model_functions

Numerical Methods:
- Root finding: Brent's method, scipy.optimize.root_scalar
- Conservation schemes: Numerical Recipes

Experiments:
- Laboratory astrophysics: Drake (2006), "High-Energy-Density Physics"
- Radiative shocks: GEKKO XII, Omega, NIF facilities

Code Development:
- D.Oporto, University of York (2022-2026)
- RadMag collaboration
- Version history: v1 (basic) → v13 (optimized gamma model)

================================================================================
UPDATES & VERSION HISTORY
================================================================================

v13 (Feb 2026) - Current:
- Added gamma(ρ,T) model option
- Optimized solver strategies
- ~2x performance improvement
- Enhanced conservation checks
- Organized solver output structure

v12 (Jan 2026):
- Adaptive grid refinement
- Smart initial guess with extrapolation
- Cached ionization states
- Progress bars (tqdm)

v11 (Dec 2025):
- Theory precomputation
- Multi-strategy solver
- Improved hydro mode

v10 (Nov 2025):
- Separated hydro and MHD modes
- Enhanced error handling
- Better convergence

v1-v9:
- Initial development
- Basic solver
- Theory models
- Conservation checks

================================================================================
CONTACT & SUPPORT
================================================================================

For questions, bug reports, or feature requests:
- D.Oporto: daniel.portopalacios@york.ac.uk

Code repository:
- [Add if available]

Related codes:
- Radiative precursor model: streak_foam_Expansion_v4_Ts_of_us_py_cc_v10_2.py
- Uses ShockSolver output from this code

Documentation:
- This README file
- Inline code comments
- shock_solver.py documentation

================================================================================
END OF README
================================================================================
