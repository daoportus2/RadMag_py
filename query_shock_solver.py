"""
query_shock_solver.py - IMPROVED VERSION

Automatically finds and loads the BEST shock solver based on:
1. Velocity range coverage (prefers wider range)
2. Data point density (more points = better interpolation)
"""

from shock_solver import ShockSolver
import numpy as np
from pathlib import Path

# ============================================================
# INPUT: UPSTREAM CONDITIONS
# ============================================================

# Define your upstream parameters
B0 = 0          # Magnetic field [T] (set to 0 for hydro)
R = 5       # Magnetic Reynolds number
Z = 54           # Atomic number (Xenon)
P0 = 100         # Pressure [mbar]
T0 = 300         # Temperature [K]

# Velocities to query (in km/s)
velocities_kms = [40, 50, 60, 75, 80, 100, 120, 150]

# Base directory where all solvers are saved
BASE_SOLVER_DIR = Path(r'C:\Users\oportus.d\Documents\RadMag_model\Ratios\shock_solvers')

save_results = False  # Set to False if you don't want to save
FORCE_SOLVER_FILE = None  # None for bets solver Or: 'solver_Z54_P100mbar_T300K_v30-200kms.pkl'

# ============================================================
# AUTOMATICALLY FIND THE CORRECT SOLVER
# ============================================================

print("\n" + "="*70)
print("FINDING SHOCK SOLVER")
print("="*70)

# Determine mode
IS_HYDRO = (B0 == 0.0)
mode_dir = "hydro" if IS_HYDRO else "mhd"

# Build path to solver
if IS_HYDRO:
    solver_dir = BASE_SOLVER_DIR / mode_dir
else:
    # Handle R = inf case
    if np.isinf(R):
        solver_dir = BASE_SOLVER_DIR / mode_dir / f"B{B0:.0f}_Rinf"
    else:
        solver_dir = BASE_SOLVER_DIR / mode_dir / f"B{B0:.0f}_R{R:.0f}"

# Search for solver file matching parameters
solver_pattern = f'solver_Z{Z}_P{P0:.0f}mbar_T{T0:.0f}K_*.pkl'
matching_files = list(solver_dir.glob(solver_pattern))

if len(matching_files) == 0:
    print(f"❌ ERROR: No solver found!")
    print(f"   Searched in: {solver_dir}")
    print(f"   Pattern: {solver_pattern}")
    print(f"\n   Available solvers in directory:")
    if solver_dir.exists():
        all_files = list(solver_dir.glob('*.pkl'))
        if all_files:
            for f in all_files:
                print(f"     - {f.name}")
        else:
            print(f"     (no .pkl files found)")
    else:
        print(f"     Directory does not exist: {solver_dir}")
    exit(1)

# ============================================================
# SELECT BEST SOLVER IF MULTIPLE FOUND
# ============================================================

# Optional: Force specific solver (set to None for automatic selection)

if FORCE_SOLVER_FILE:
    solver_path = solver_dir / FORCE_SOLVER_FILE
    if not solver_path.exists():
        print(f"❌ ERROR: Forced solver not found: {solver_path}")
        exit(1)
    print(f"✓ Using forced solver: {FORCE_SOLVER_FILE}")
    matching_files = [solver_path]
    
    
elif len(matching_files) > 1:
    print(f"\n⚠ Multiple solvers found ({len(matching_files)}):")
    
    # Analyze each solver
    solver_info = []
    
    for f in matching_files:
        # Parse velocity range from filename
        # Format: solver_Z54_P100mbar_T300K_v30-200kms.pkl
        try:
            v_part = f.stem.split('_v')[-1].replace('kms', '')
            v_min_str, v_max_str = v_part.split('-')
            v_min = float(v_min_str)
            v_max = float(v_max_str)
            v_range = v_max - v_min
            
            # Load solver to get number of data points
            temp_solver = ShockSolver.load(str(f))
            n_points = temp_solver.n_points
            
            # Calculate quality score
            # Priority: wider range, more points
            coverage_score = v_range  # Favor wider range
            density_score = n_points / v_range  # Points per km/s
            
            # Check if it covers all requested velocities
            velocities_ms = np.array([v * 1e3 for v in velocities_kms])
            covers_all = all((temp_solver.u0_range[0] <= v <= temp_solver.u0_range[1]) 
                           for v in velocities_ms)
            
            solver_info.append({
                'path': f,
                'v_min': v_min,
                'v_max': v_max,
                'v_range': v_range,
                'n_points': n_points,
                'density': density_score,
                'covers_all': covers_all,
                'coverage_score': coverage_score
            })
            
            print(f"\n  {f.name}")
            print(f"    Range: {v_min:.0f} - {v_max:.0f} km/s (Δv = {v_range:.0f} km/s)")
            print(f"    Points: {n_points} ({density_score:.1f} points/km/s)")
            print(f"    Covers all requested velocities: {'✓ Yes' if covers_all else '✗ No'}")
            
        except Exception as e:
            print(f"\n  ⚠ Could not parse {f.name}: {e}")
            continue
    
    if not solver_info:
        print("\n❌ ERROR: Could not parse any solver files!")
        exit(1)
    
    # ============================================================
    # SELECTION STRATEGY
    # ============================================================
    
    print("\n" + "-"*70)
    print("SELECTION STRATEGY:")
    print("-"*70)
    
    # Strategy 1: Prefer solver that covers all requested velocities
    solvers_covering_all = [s for s in solver_info if s['covers_all']]
    
    if solvers_covering_all:
        print("✓ Found solver(s) covering all requested velocities")
        
        # Among those covering all, prefer:
        # 1. Widest range (more data = more useful)
        # 2. Higher density (better interpolation)
        best_solver = max(solvers_covering_all, 
                         key=lambda s: (s['v_range'], s['density']))
        
        print(f"  Selected: Widest range with good density")
    else:
        print("⚠ No solver covers all requested velocities")
        print("  Selecting widest range available")
        
        # Pick widest range
        best_solver = max(solver_info, key=lambda s: s['v_range'])
    
    solver_path = best_solver['path']
    
    print(f"\n✓ SELECTED: {solver_path.name}")
    print(f"  Range: {best_solver['v_min']:.0f} - {best_solver['v_max']:.0f} km/s")
    print(f"  Points: {best_solver['n_points']} ({best_solver['density']:.1f} pts/km/s)")
    print(f"  Covers all queries: {'✓ Yes' if best_solver['covers_all'] else '✗ No'}")

else:
    solver_path = matching_files[0]
    print(f"\n✓ Found solver: {solver_path.name}")

print(f"  Location: {solver_dir}")

# ============================================================
# LOAD SOLVER
# ============================================================

solver = ShockSolver.load(str(solver_path))

# Verify parameters match
print(f"\n✓ Solver loaded successfully")
print(f"  Parameters: B0={solver.B0} T, R={solver.R}, Z={solver.Z}, P0={solver.P0} mbar, T0={solver.T0} K")
print(f"  Valid range: {solver.u0_range[0]/1e3:.1f} - {solver.u0_range[1]/1e3:.1f} km/s")
print(f"  Data points: {solver.n_points}")

# ============================================================
# QUERY MULTIPLE VELOCITIES
# ============================================================

print("\n" + "="*70)
print("QUERYING MULTIPLE VELOCITIES")
print("="*70)

# Convert to m/s
velocities_ms = np.array([v * 1e3 for v in velocities_kms])

# Query solver
results = solver(velocities_ms)

# ============================================================
# DISPLAY RESULTS - TABLE FORMAT
# ============================================================

print("\n" + "="*85)
print(f"{'u0':>8} {'T1':>10} {'T1':>10} {'r':>8} {'u1':>10} {'B1':>10} {'rho1':>12}")
print(f"{'[km/s]':>8} {'[eV]':>10} {'[K]':>10} {'':>8} {'[km/s]':>10} {'[T]':>10} {'[kg/m3]':>12}")
print("="*85)

for i in range(len(velocities_kms)):
    # Check if result is valid (not NaN)
    if np.isfinite(results['T1_eV'][i]):
        print(f"{velocities_kms[i]:8.1f} "
              f"{results['T1_eV'][i]:10.2f} "
              f"{results['T1'][i]:10.0f} "
              f"{results['r'][i]:8.2f} "
              f"{results['u1_kms'][i]:10.2f} "
              f"{results['B1'][i]:10.2f} "
              f"{results['rho1'][i]:12.3e}")
    else:
        # Velocity out of range
        print(f"{velocities_kms[i]:8.1f} {'OUT OF RANGE':>62}")

print("="*85)

# ============================================================
# ADDITIONAL ANALYSIS
# ============================================================

print("\n" + "="*70)
print("ADDITIONAL ANALYSIS")
print("="*70)

# Temperature jump
valid_mask = np.isfinite(results['T1_eV'])
if valid_mask.any():
    T0_eV = solver.T0 / 11605
    delta_T_eV = results['T1_eV'][valid_mask] - T0_eV
    
    print(f"\nTemperature increases:")
    print(f"  Minimum ΔT: {np.min(delta_T_eV):.2f} eV (at u0={velocities_kms[np.where(valid_mask)[0][np.argmin(delta_T_eV)]]:.1f} km/s)")
    print(f"  Maximum ΔT: {np.max(delta_T_eV):.2f} eV (at u0={velocities_kms[np.where(valid_mask)[0][np.argmax(delta_T_eV)]]:.1f} km/s)")
    
    # Compression ratios
    r_values = results['r'][valid_mask]
    print(f"\nCompression ratios:")
    print(f"  Minimum r: {np.min(r_values):.2f}")
    print(f"  Maximum r: {np.max(r_values):.2f}")
    
    # Magnetic field amplification (MHD only)
    if solver.B0 > 0:
        B_amplification = results['B1'][valid_mask] / solver.B0
        print(f"\nMagnetic field amplification (B1/B0):")
        print(f"  Minimum: {np.min(B_amplification):.2f}x")
        print(f"  Maximum: {np.max(B_amplification):.2f}x")

# Count out-of-range queries
n_out_of_range = np.sum(~valid_mask)
if n_out_of_range > 0:
    print(f"\n⚠ WARNING: {n_out_of_range}/{len(velocities_kms)} velocities out of solver range!")
    print(f"  Solver range: {solver.u0_range[0]/1e3:.1f} - {solver.u0_range[1]/1e3:.1f} km/s")
    print(f"  Consider using a solver with wider velocity coverage.")

# ============================================================
# SAVE RESULTS TO FILE (OPTIONAL)
# ============================================================



if save_results:
    if np.isinf(R):
        output_file = solver_dir / f'query_results_B{B0:.0f}_Rinf_Z{Z}_P{P0:.0f}mbar.txt'
    else:
        output_file = solver_dir / f'query_results_B{B0:.0f}_R{R:.0f}_Z{Z}_P{P0:.0f}mbar.txt'
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("SHOCK SOLVER QUERY RESULTS\n")
        f.write("=" * 85 + "\n")
        f.write(f"Solver: {solver_path.name}\n")
        f.write(f"Parameters: B0={solver.B0} T, R={solver.R}, Z={solver.Z}, P0={solver.P0} mbar, T0={solver.T0} K\n")
        f.write("\n" + "=" * 85 + "\n")
        f.write(f"{'u0':>8} {'T1':>10} {'T1':>10} {'r':>8} {'u1':>10} {'B1':>10} {'rho1':>12}\n")
        f.write(f"{'[km/s]':>8} {'[eV]':>10} {'[K]':>10} {'':>8} {'[km/s]':>10} {'[T]':>10} {'[kg/m3]':>12}\n")
        f.write("=" * 85 + "\n")
        
        for i in range(len(velocities_kms)):
            if np.isfinite(results['T1_eV'][i]):
                f.write(f"{velocities_kms[i]:8.1f} "
                       f"{results['T1_eV'][i]:10.2f} "
                       f"{results['T1'][i]:10.0f} "
                       f"{results['r'][i]:8.2f} "
                       f"{results['u1_kms'][i]:10.2f} "
                       f"{results['B1'][i]:10.2f} "
                       f"{results['rho1'][i]:12.3e}\n")
            else:
                f.write(f"{velocities_kms[i]:8.1f} OUT OF RANGE\n")
        
        f.write("=" * 85 + "\n")
    
    print(f"\n✓ Results saved to: {output_file}")

print("\n" + "="*70)
print("QUERY COMPLETE!")
print("="*70 + "\n")
