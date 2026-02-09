# -*- coding: utf-8 -*-
"""
Created on Wed Feb  4 12:58:50 2026

@author: oportus.d
"""

"""
shock_solver.py

Interpolation-based radiative MHD shock solver.
Can be imported and used independently.
"""

import numpy as np
from scipy.interpolate import interp1d
import pickle

class ShockSolver:
    """
    Radiative MHD shock solver with interpolation.
    
    Usage:
        solver = ShockSolver(vit, u1_sol, T1_sol, rho1_sol, B1_sol,
                            B0, T0, P0, Z, R, rho0)
        result = solver(65e3)  # Get solution at 65 km/s
        print(result['T1_eV'])  # Access temperature
    """
    
    def __init__(self, vit, u1_sol, T1_sol, rho1_sol, B1_sol, 
                 B0, T0, P0, Z, R, rho0):
        """Initialize from solved arrays."""
        
        self.B0 = float(B0)
        self.T0 = float(T0)
        self.P0 = float(P0)
        self.Z = int(Z)
        self.R = float(R)
        self.rho0 = float(rho0)
        self.is_hydro = (B0 == 0.0)
        
        # Get valid points
        valid = (np.isfinite(u1_sol) & np.isfinite(T1_sol) & 
                 np.isfinite(rho1_sol) & np.isfinite(B1_sol))
        
        n_valid = valid.sum()
        if n_valid < 2:
            raise ValueError(f"Not enough valid solutions ({n_valid} points)")
        
        u0_valid = vit[valid]
        self.u0_range = (float(u0_valid.min()), float(u0_valid.max()))
        self.n_points = n_valid
        
        # Create interpolators (cubic for smoothness, linear as fallback)
        try:
            kind = 'cubic' if n_valid >= 4 else 'linear'
            self._interp_u1 = interp1d(u0_valid, u1_sol[valid], kind=kind, 
                                        bounds_error=False, fill_value=np.nan)
            self._interp_T1 = interp1d(u0_valid, T1_sol[valid], kind=kind,
                                        bounds_error=False, fill_value=np.nan)
            self._interp_rho1 = interp1d(u0_valid, rho1_sol[valid], kind=kind,
                                          bounds_error=False, fill_value=np.nan)
            self._interp_B1 = interp1d(u0_valid, B1_sol[valid], kind=kind,
                                        bounds_error=False, fill_value=np.nan)
        except Exception as e:
            raise ValueError(f"Failed to create interpolators: {e}")
        
        print(f"\n{'='*70}")
        print("✓ SHOCK SOLVER CREATED")
        print(f"{'='*70}")
        print(f"  Mode: {'Hydrodynamic' if self.is_hydro else 'MHD'}")
        print(f"  Valid velocity range: {self.u0_range[0]/1e3:.1f} - {self.u0_range[1]/1e3:.1f} km/s")
        print(f"  Interpolation points: {self.n_points}")
        print(f"  Parameters: B0={self.B0} T, T0={self.T0} K, P0={self.P0} mbar, Z={self.Z}, R={self.R}")
        print(f"{'='*70}\n")
    
    def __call__(self, u0_ms, return_dict=True):
        """
        Get downstream parameters for given upstream velocity.
        
        Parameters
        ----------
        u0_ms : float or array-like
            Upstream velocity [m/s]
        return_dict : bool
            If True, return dict. If False, return tuple (u1, T1, rho1, B1)
            
        Returns
        -------
        dict or tuple
            Downstream parameters
        """
        u0 = np.asarray(u0_ms, dtype=float)
        scalar_input = u0.ndim == 0
        u0 = np.atleast_1d(u0)
        
        # Interpolate
        u1 = self._interp_u1(u0)
        T1 = self._interp_T1(u0)
        rho1 = self._interp_rho1(u0)
        B1 = self._interp_B1(u0)
        
        if scalar_input:
            u0, u1, T1, rho1, B1 = u0[0], u1[0], T1[0], rho1[0], B1[0]
        
        if return_dict:
            return {
                'u0': u0,              # m/s
                'u1': u1,              # m/s
                'T1': T1,              # K
                'rho1': rho1,          # kg/m³
                'B1': B1,              # T
                'r': rho1 / self.rho0, # compression ratio
                'T1_eV': T1 / 11605,   # eV
                'u0_kms': u0 / 1e3,    # km/s
                'u1_kms': u1 / 1e3,    # km/s
            }
        else:
            return u1, T1, rho1, B1
    
    def __repr__(self):
        return (f"ShockSolver(mode={'Hydro' if self.is_hydro else 'MHD'}, "
                f"B0={self.B0}T, range={self.u0_range[0]/1e3:.0f}-{self.u0_range[1]/1e3:.0f} km/s)")
    
    def info(self):
        """Print detailed solver information."""
        print(f"\n{'='*70}")
        print("SHOCK SOLVER INFORMATION")
        print(f"{'='*70}")
        print(f"  Mode: {'Hydrodynamic (B0=0)' if self.is_hydro else 'Magnetohydrodynamic'}")
        print(f"\n  Upstream Parameters:")
        print(f"    B0 = {self.B0} T")
        print(f"    T0 = {self.T0} K ({self.T0/11605:.2f} eV)")
        print(f"    P0 = {self.P0} mbar")
        print(f"    ρ0 = {self.rho0:.3e} kg/m³")
        print(f"    Z  = {self.Z} (Xenon)")
        print(f"    R  = {self.R if np.isfinite(self.R) else '∞'}")
        print(f"\n  Solver Coverage:")
        print(f"    Valid range: {self.u0_range[0]/1e3:.1f} - {self.u0_range[1]/1e3:.1f} km/s")
        print(f"    Data points: {self.n_points}")
        print(f"    Interpolation: {'Cubic' if self.n_points >= 4 else 'Linear'} spline")
        print(f"{'='*70}\n")
    
    def save(self, filename):
        """Save solver to file."""
        with open(filename, 'wb') as f:
            pickle.dump(self, f)
        print(f"✓ Solver saved to: {filename}")
    
    @staticmethod
    def load(filename):
        """Load solver from file."""
        with open(filename, 'rb') as f:
            solver = pickle.load(f)
        print(f"✓ Solver loaded from: {filename}")
        return solver