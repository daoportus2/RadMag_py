# -*- coding: utf-8 -*-
"""
Created on Mon Sep 23 13:50:51 2024

@author: oportus.d
"""

# -*- coding: utf-8 -*-
"""
Created on Thu Sep 19 11:34:59 2024

@author: oportus.d
"""
import numpy as np
from scipy import constants
from scipy.optimize import fsolve

import periodictable
import matplotlib.pyplot as plt
from numpy import trapz
from scipy import optimize
from scipy.optimize import fsolve
import sympy as sym
import math
#%%
#plt.close('all')
#%%
#%% Constants
#https://docs.scipy.org/doc/scipy/reference/constants.html#module-scipy.constants
k = constants.k#1.380649* 10**(-23) #Boltzmann const, SI
e_ch = constants.elementary_charge #electron charge in C
mu0 = constants.mu_0#1.25663706127*10**(-6) 
Na = constants.N_A
mh = periodictable.elements[1].mass / Na #hydrogen mas in kg == atomic mass/avogadro number
h = constants.Planck
c = constants.speed_of_light
Ry = constants.Rydberg
Eh = h*c*Ry/e_ch #Hydrogen ionization energy in eV
mp = constants.proton_mass
u2kg = constants.physical_constants['atomic mass unit-kilogram relationship'][0] #atomic unit (1 Dalton = 1 a.m.u) to kg = 1000/Na. The factor 1000 is because we pass from gr (units in Na) to kg (SI units)
#%% Conversion units
bar2p = 1e5
m = 1e-3
g2kg = 1e-03 #gram to kilogram
ms2kms = 1e-3
km3_to_gcm3 = 1e-3 #k/m3 to g/cm3 = g/cc
km2m = 1e3 #1km = 1000m
K2eV = (e_ch/k)**(-1)
#%%
#%%
PathSaveFig = 'C:/Users/oportus.d/Documents/RadMag_model/Ratios/'
#%% Constants
#https://docs.scipy.org/doc/scipy/reference/constants.html#module-scipy.constants
k = constants.k#1.380649* 10**(-23) #Boltzmann const, SI
e_ch = constants.elementary_charge #electron charge in C
mu0 = constants.mu_0#1.25663706127*10**(-6) 
Na = constants.N_A
mh = periodictable.elements[1].mass / Na #hydrogen mas in kg == atomic mass/avogadro number
me = constants.electron_mass
h = constants.Planck
c = constants.speed_of_light
Ry = constants.Rydberg
Eh = h*c*Ry/e_ch #Hydrogen ionization energy in eV
mp = constants.proton_mass
sigma = constants.Stefan_Boltzmann
ar = 4*sigma/c
#%% Conversion units
bar2p = 1e5
m = 1e-3
g2kg = 1e-03 #gram to kilogram
ms2kms = 1e-3
km3_to_gcm3 = 1e-3 #k/m3 to g/cm3 = g/cc
km2m = 1e3 #1km = 1000m
K2eV = (e_ch/k)**(-1)
     # Hydro equations with radiation and B

#comp =(gamma+1)/(gamma-1) # Compression estimée pour aider à la résolution
# %% density function
def densidad(P,T,z):
    '''

    Parameters
    ----------
    P : pressure in mbar .
    T : temperature in K
    z : atomic number.

    Returns
    -------
    density in kg/m3

    '''
    P = P*m*bar2p
    element = periodictable.elements[z]
    a = element.mass #*g2kg ## atomic weight = gram/mol. https://webbook.nist.gov/cgi/inchi?ID=C7440633&Mask=1
    #
    
    rho = P*(a*u2kg)/(k*T) #should be k*T*(1*Ionization_degree)  #a*mh
    return rho

#%% Alfven velocity
def Alfven_vel(B,rho):
    '''
    

    Parameters
    ----------
    B : magnetic field in T.
    rho : density in kg/m3.

    Returns
    -------
    va : Alfven velocity in m/s.

    '''
    va = B/np.sqrt(mu0*rho)
    return va
#%% degio(rho,T,z) Ionization degree

    
def degio(rho,T,z):
    '''
    This function is made to calculate 
    the ionization degree according to the Thomas-Fermi model
    using as reference Salzmann, David. Atomic physics in hot plasmas.
    Oxford University Press, USA, 1998. pp. 23-32


    Parameters
    ----------
    rho : Density k/m3 (in the book is in g/cc)
    
    T : Ambient (upstream) temperature in K (in the book is in eV)
    
    z : Atomic number 
    
    a : Atomic weight in atomic units. e.g: For Hydrogen (z = 1) the 
    atomic weight is 1.00784 u

    Returns
    -------
    
    Ionization degree. see Salzman pp.32 eq 2.4.44

    '''
    #%%% we transform our input values in units according to the book 
    rho = rho*km3_to_gcm3 #now is in g/cc
    T = T*K2eV
    a = periodictable.elements[z].mass
    #%%%define some constant 
    R=rho/(z*a);
    
    T0=T/(z**(4/3));
    Tf=T0/(1+T0);
    #%%%
    alpha=14.3139;
    beta=0.6624;
    #%%%
    a1=3.323e-3;
    a2=0.971832;
    a3=9.26148e-5;
    a4=3.10165;
    #%%%
    b0=-1.7630;
    b1=1.43175;
    b2=0.315463;
    #%%%
    c1=-0.366667;
    c2=0.983333;
    #%%%
    A = a1*(T0**a2)+a3*(T0**a4);
    #%%%
    B = -np.exp(b0+b1*Tf+b2*Tf**7);
    #%%%
    C=c1*Tf+c2;
    #%%%
    invC=1/C
    #%%%
    Q1=A*(R**B);
    Q2=R**C+Q1**C
    Q=Q2**(invC);
    #%%%
    x=alpha*Q**(beta);
    #%%%
    zbartf=z*(x/(1+x+np.sqrt(1+2*x)));
    #%%%

    return zbartf
#%% ioniz1(zbar,z)

def ioniz1(zbar,z):
    '''
    

    Parameters
    ----------
    zbar : ionization degree.
    z : Atomic number

    Returns
    -------
    Ionization energy in eV. See Salzman pp.32 eq 2.4.44

    '''
    #%%%
    x = zbar/z
    
    I = (2/3)**(2/3) * Eh* (x**2)/((1-x)**(2/3))
    
    pot1 = z**(4/3) * I
    
    return pot1
#%% energy1( rho,T,z,a )

def energy1( rho,T,z):
    '''
    
    Now we know the ionization potential 
    for just one ionization degreee but in a plasma we 
    need to sum the energy over all the inization stages.
    That's what we will do now
    
    Parameters
    ----------
    rho : density kg/m3.
    T : Temperature K
    z : atomic number

    Returns
    -------
    Ionization total enery in J

    '''
    mode = 'discrete'
    # if we consider or not continuous states of ionization
    zbar = degio(rho,T,z) 
    # of course, for physical meaning, we need a int zbar 

    if mode == 'conti':
        zentier = zbar
        interval = np.linspace(0,zentier,1000)
    elif mode == 'discrete':
        if np.isnan(zbar) == False:
            #print(zbar)
            zentier = int(zbar)
            interval = range(1,zentier)
        else:
            zentier = 1
            interval = range(1,zentier)

    # we define a zero energy at be begining 
    energyMatrix = []
    energy = 0
    Zmatrix = np.linspace(0,zentier,1000)
    #and we start to sum the energy for every ionization degree
    for i in interval:#range(1,zentier):
        #energyMatrix.append(ioniz1(i,z))
        energy = energy+ioniz1(i,z)
    return energy*e_ch #we pass from eV to J. For that we multiply for elementan charge #np.sum(energyMatrix)
#%%

#%%
def gamma_drake_TF(rho_SI, T_K, Zatomic, chi_H_eV=13.6):
    """
    Compute Drake effective gamma using TF ionization degree from degio().

    Inputs
    ------
    rho_SI : float
        Mass density in SI [kg/m^3]
    T_K : float or array-like
        Temperature in [K]
    Zatomic : int
        Atomic number (e.g. Xe = 54)
    chi_H_eV : float
        Hydrogen ionization energy in eV (default 13.6 eV)

    Returns
    -------
    gamma : float or np.ndarray
        Effective gamma_Drake at (rho_SI, T_K)
    Zion : float or np.ndarray
        Ionization degree returned by degio (clipped to [0, Zatomic])
    """
    T_K = np.asarray(T_K, dtype=float)

    # Ionization degree (try vector call; fallback to loop if needed)
    try:
        Zion = np.asarray(degio(rho_SI, T_K, Zatomic), dtype=float)
    except Exception:
        Zion = np.array([float(degio(rho_SI, float(Ti), Zatomic)) for Ti in T_K], dtype=float)

    Zion = np.clip(Zion, 0.0, float(Zatomic))


    # Convert kT to eV: k_B [eV/K] * T [K]
    kB_eV_per_K = 8.617333262e-5
    kT_eV = kB_eV_per_K * T_K

    # Drake A-term and gamma
    Aterm = Zion * (1.0 + 2.0 * Zion) * chi_H_eV / kT_eV
    gamma = (15.0 + Aterm) / (9.0 + Aterm)

    # Return scalar if scalar input

    return gamma
#%%
# -*- coding: utf-8 -*-
"""
Created on Fri Jan  9 11:00:31 2026

@author: oportus.d
"""


# ============================================================
# INPUT OPTIONS (edit here)
# ============================================================
INCLUDE_RADIATION_DEFAULT = False   # if True: LTE radiation (Pr=aT^4/3, e_rad=aT^4/rho)
DR_FRAC_DEFAULT = 1e-4             # rho finite-diff step for chi_rho
DT_FRAC_DEFAULT = 1e-4             # T finite-diff step for cv and chi_T (single-point mode)

# ============================================================
# Xenon-only "Cox-style" gamma = cp/cv from TF mean ionization
# gamma_xe(rho_si, T_K, ...) returns gamma at (rho, T).
# ============================================================


# -----------------------------
# Xenon ionization energies χ_j [eV], Xe^{j+} -> Xe^{(j+1)+}, j=0..53
# -----------------------------
CHI_XE_eV = np.array([
    12.1298437, 20.975, 31.05, 42.20, 54.1, 66.703, 91.6, 105.9778, 179.84, 202.0,
    229.02, 255.0, 281.0, 314.0, 343.0, 374.0, 404.0, 434.0, 549.0, 582.0,
    616.0, 650.0, 700.0, 736.0, 818.0, 857.0, 1493.0, 1571.0, 1653.0, 1742.0,
    1826.0, 1919.0, 2023.0, 2113.0, 2209.0, 2300.0, 2556.0, 2637.0, 2726.0, 2811.0,
    2975.0, 3068.0, 3243.0, 3333.8, 7660.0, 7889.0, 8144.0, 8382.0, 8971.0, 9243.0,
    9581.0, 9810.37, 40271.73, 41299.892
], dtype=float)

# -----------------------------
# Constants (SI)
# -----------------------------
kB = 1.380649e-23               # J/K
m_u = 1.66053906660e-27         # kg
eV_to_J = 1.602176634e-19       # J/eV
c = 299792458.0                 # m/s
sigma = 5.670374419e-8          # W/m^2/K^4
a_rad = 4.0 * sigma / c         # radiation constant a [J/m^3/K^4]

A_XE = 131.29
ZATOM_XE = 54


def ionization_energy_sequential_eV(Zbar, chi_eV_arr=CHI_XE_eV):
    """
    Sequential reconstruction of stored ionization energy per ion [eV/ion]
    from mean charge Zbar (continuous in Zbar):
      eps(Z) = sum_{j=0}^{m-1} chi_j + f * chi_m
    where m = floor(Z), f = Z - m, chi_m=0 if fully stripped.
    Works for scalar or array Zbar.
    """
    Zmax = len(chi_eV_arr)  # 54 for Xe
    z = np.clip(np.asarray(Zbar, dtype=float), 0.0, float(Zmax))
    m = np.floor(z).astype(int)
    f = z - m
    cum = np.concatenate(([0.0], np.cumsum(chi_eV_arr)))  # cum[m] = sum_{0..m-1} chi
    chi_m = np.where(m < Zmax, chi_eV_arr[m], 0.0)
    return cum[m] + f * chi_m


def _xe_eos_P_e_Zbar(rho_si, T_K, include_radiation):
    """
    Return (P [Pa], e [J/kg], Zbar) at given (rho_si, T_K).
    T_K can be scalar or array; rho_si must be scalar in this helper.
    """
    # mean ionization from TF model
    Zbar = np.array(degio(rho_si, np.atleast_1d(T_K), ZATOM_XE), dtype=float)
    Zbar = np.clip(Zbar, 0.0, 54.0)

    # number density of Xe ions [1/m^3]
    n_i = rho_si / (A_XE * m_u)

    # gas pressure
    P_g = n_i * kB * np.atleast_1d(T_K) * (1.0 + Zbar)

    # radiation pressure (LTE)
    if include_radiation:
        P_r = (1.0 / 3.0) * a_rad * np.atleast_1d(T_K) ** 4
    else:
        P_r = np.zeros_like(P_g)

    P = P_g + P_r

    # specific energies [J/kg]
    e_trans = 1.5 * kB * np.atleast_1d(T_K) * (1.0 + Zbar) / (A_XE * m_u)

    eps_ion_eV = ionization_energy_sequential_eV(Zbar, CHI_XE_eV)
    e_ion = (eps_ion_eV * eV_to_J) / (A_XE * m_u)

    if include_radiation:
        e_rad = a_rad * np.atleast_1d(T_K) ** 4 / rho_si
    else:
        e_rad = np.zeros_like(e_trans)

    e = e_trans + e_ion + e_rad

    # return scalars if scalar input
    if np.isscalar(T_K):
        return float(P[0]), float(e[0]), float(Zbar[0])
    return P, e, Zbar


def gamma_xe_cox(rho_si, T_K, include_radiation=INCLUDE_RADIATION_DEFAULT,
             dr_frac=DR_FRAC_DEFAULT, dt_frac=DT_FRAC_DEFAULT):
    """
    Xenon-only effective gamma = cp/cv at a single state (rho_si [kg/m^3], T_K [K]).

    Uses:
      - Zbar from TF_model_functions.degio(rho_si, T_K, 54)
      - sequential reconstruction of ionization energy from CHI_XE_eV
      - cp from: cp = cv + (P/(rho*T)) * (chi_T^2 / chi_rho)

    Notes:
      - This returns gamma=cp/cv (not Gamma1).
      - If include_radiation=True and radiation dominates, chi_rho -> 0 and gamma can become huge.
    """
    rho_si = float(rho_si)
    T_K = float(T_K)
    if rho_si <= 0 or T_K <= 0:
        raise ValueError("rho_si and T_K must be positive.")

    # --- base state
    P0, e0, _ = _xe_eos_P_e_Zbar(rho_si, T_K, include_radiation)

    # --- cv via central finite difference in T (at fixed rho)
    dT = dt_frac * T_K
    Tp = T_K + dT
    Tm = max(T_K - dT, 1e-12)  # avoid non-positive

    _, ep, _ = _xe_eos_P_e_Zbar(rho_si, Tp, include_radiation)
    _, em, _ = _xe_eos_P_e_Zbar(rho_si, Tm, include_radiation)
    cv = (ep - em) / (Tp - Tm)  # J/kg/K

    # --- chi_T via finite difference in T
    PpT, _, _ = _xe_eos_P_e_Zbar(rho_si, Tp, include_radiation)
    PmT, _, _ = _xe_eos_P_e_Zbar(rho_si, Tm, include_radiation)
    dPdT = (PpT - PmT) / (Tp - Tm)
    chi_T = (T_K / P0) * dPdT

    # --- chi_rho via finite difference in rho (at fixed T)
    dr = dr_frac * rho_si
    rhop = rho_si + dr
    rhom = max(rho_si - dr, 1e-30)

    PpR, _, _ = _xe_eos_P_e_Zbar(rhop, T_K, include_radiation)
    PmR, _, _ = _xe_eos_P_e_Zbar(rhom, T_K, include_radiation)
    dPdrho = (PpR - PmR) / (rhop - rhom)
    chi_rho = (rho_si / P0) * dPdrho

    # --- cp, gamma
    tiny = 1e-300
    chi_rho_safe = chi_rho if abs(chi_rho) > tiny else (np.sign(chi_rho) * tiny + tiny)

    cp = cv + (P0 / (rho_si * T_K)) * (chi_T**2 / chi_rho_safe)
    gamma = cp / cv
    return gamma


# ============================================================
# Example usage (delete or keep)
# ============================================================
#if __name__ == "__main__":
 #   rho_example = 0.544  # kg/m^3  (5.44e-4 g/cc)
  #  T_example = 20*11605    # K
   # g = gamma_xe(rho_example, T_example, include_radiation=False)
    #print("gamma_xe(rho, T) =", g)
#%%

# ============================================================
# Xe data: ionization energies χ_j [eV], Xe^{j+} -> Xe^{(j+1)+}, j=0..53
# ============================================================

# ============================================================
# Constants (SI)
# ============================================================
kB = 1.380649e-23               # J/K
m_u = 1.66053906660e-27         # kg
c = 299792458.0                 # m/s
sigma = 5.670374419e-8          # W/m^2/K^4
a_rad = 4.0 * sigma / c         # radiation constant a [J/m^3/K^4]

A_XE = 131.29
ZATOM_XE = 54
EPS = 1e-300


def gamma_cox_explicit_xe(rho_si: float, T_K: float, include_radiation: bool = True) -> float:
    """
    Cox-explicit gamma model for Xenon (Xe only), using:
      - Cox & Giuli Eq. (9.154) for Xi
      - Cox & Giuli Eq. (9.162) for chi_rho
      - Cox & Giuli Eq. (9.164) for Gamma1
      - gamma = Gamma1 / chi_rho

    Inputs (SI):
      rho_si : density [kg/m^3]
      T_K    : temperature [K]
      include_radiation : if True uses LTE Pr=(1/3)aT^4; if False Pr=0 (beta=1)

    Ionization:
      Zbar(rho,T) from your TF model degio(rho_si, T_K, 54)

    Mapping TF -> Cox two-stage variables:
      bar_y = Zbar
      y     = frac(Zbar)
      v     = 1
      chi   = chi_{floor(Zbar)} (eV)

    Output:
      gamma = cp/cv (dimensionless)
    """
    rho_si = float(rho_si)
    T_K = float(T_K)
    if rho_si <= 0.0 or T_K <= 0.0:
        raise ValueError("rho_si and T_K must be positive.")

    # --- mean ionization (scalar)
    Zbar = float(np.clip(degio(rho_si, np.array([T_K]), ZATOM_XE)[0], 0.0, 54.0))

    # Cox mapping
    bar_y = Zbar
    m = int(np.floor(Zbar))
    y = Zbar - m
    v = 1.0

    # chi = chi_{floor(Z)}
    if 0 <= m < len(CHI_XE_eV):
        chi_eV = float(CHI_XE_eV[m])
    else:
        chi_eV = 0.0

    # chi/(kT) with kT in eV
    kT_eV = T_K / 11604.51812
    chi_over_kT = chi_eV / max(kT_eV, EPS)

    # --- LTE pressures -> beta = Pg/P
    n_i = rho_si / (A_XE * m_u)
    Pg = n_i * kB * T_K * (1.0 + bar_y)

    if include_radiation:
        Pr = (1.0 / 3.0) * a_rad * (T_K**4)
    else:
        Pr = 0.0

    P = Pg + Pr
    beta = Pg / max(P, EPS)
    beta_s = min(max(beta, EPS), 1.0)  # clip to avoid division by 0 in (1-beta)/beta

    # --- Xi (Cox Eq. 9.154)
    y1my = y * (1.0 - y)
    num_Xi = 2.0 * bar_y * y1my * v
    den_Xi = bar_y * (1.0 + bar_y) + y1my * v
    Xi = num_Xi / den_Xi if den_Xi > 0.0 else 0.0

    # --- chi_rho (Cox Eq. 9.162)
    chi_rho = (2.0 * beta_s) / max(2.0 + Xi, EPS)

    # --- Gamma1 (Cox Eq. 9.164)
    Aterm = 4.0 * (1.0 - beta_s) / beta_s
    Bterm = 2.5 + chi_over_kT
    Cterm = 1.5 + chi_over_kT

    num = (4.0 - 3.0 * beta_s) * (8.0 - 3.0 * beta_s) + 12.0 * beta_s * (1.0 - beta_s) \
          + (beta_s**2) * Xi * (Aterm + Bterm)**2

    den = 3.0 * (8.0 - 7.0 * beta_s) + beta_s * Xi * (
        12.0 * (1.0 - beta_s) / beta_s + (Cterm * Bterm - chi_over_kT)
    )

    Gamma1 = num / max(den, EPS)

    # --- gamma = Gamma1 / chi_rho
    gamma = Gamma1 / max(chi_rho, EPS)
    return float(gamma)
#%%
# ============================================================
# Xenon-only data (successive ionization energies) for Doss–Cox
# χ_j [eV] for Xe^{j+} -> Xe^{(j+1)+}, j = 0..53
# ============================================================

ZATOM_XE = 54


def gamma_doss_cox_xe(rho_si: float, T_K: float, eps_frac: float = 1e-10) -> float:
    """
    Doss–Cox gamma model for *Xenon only*.

    Inputs (SI):
        rho_si : density [kg/m^3]
        T_K    : temperature [K]
    Output:
        gamma = cp/cv (dimensionless)

    Model ingredients:
      - Zbar(rho,T) from your TF model: degio(rho_si, T_K, 54)
      - Cox-like closed form (your Eq. 1.18), using:
          Z     = mean ionization
          [Z]   = fractional part of Z
          chi   = ionization energy chi_{floor(Z)} (eV), i.e. stage m->m+1

    Notes:
      - The formula is singular when [Z] -> 0 or 1 (no partial ionization).
        In those limits we return the monatomic ideal-gas value gamma = 5/3.
      - Uses kT in eV, so kT[eV] = T[K] / 11604.51812.
    """
    rho_si = float(rho_si)
    T_K = float(T_K)
    if rho_si <= 0 or T_K <= 0:
        raise ValueError("rho_si and T_K must be positive.")

    # Mean ionization from TF model
    Z = float(np.clip(degio(rho_si, np.array([T_K]), ZATOM_XE)[0], 0.0, 54.0))

    # If essentially neutral or fully stripped, gamma -> 5/3
    if (Z <= eps_frac) or (Z >= 54.0 - eps_frac):
        return 5.0 / 3.0

    m = int(np.floor(Z))
    f = Z - m  # fractional part [Z]

    # If nearly integer ionization, Cox form is ill-conditioned; use ideal-gas limit
    if (f <= eps_frac) or (f >= 1.0 - eps_frac):
        return 5.0 / 3.0

    # ionization energy for transition m -> m+1
    if m < 0:
        return 5.0 / 3.0
    if m >= len(CHI_XE_eV):
        return 5.0 / 3.0
    chi = float(CHI_XE_eV[m])  # eV

    # kT in eV
    kT_eV = T_K / 11604.51812

    # --- Cox Eq. (1.18) as implemented in your scan code
    denA = (Z + 1.0) / (f - f**2) + (f / Z)
    num = 5.0 + 2.0 * (chi / kT_eV + 2.5)**2 / denA

    numB = Z * (f - 1.0) * f * (15.0 * (kT_eV**2) + 12.0 * kT_eV * chi + 4.0 * (chi**2))
    denB = 2.0 * (kT_eV**2) * (f - f**2 + Z**2 + Z)
    den = 3.0 - (numB / denB)

    return float(num / den)
#%% EQ. Definitions
def momentum(velocity,density):
    return velocity*density
def Newton(density,velocity):
    return density* (velocity**2)

def F_th(Kbar,density,temperature):
    #kbar = 
    return Kbar*density*temperature

def Flux_thermal(velocity,density,temperature,gamma,Kbar):
    return velocity*density*temperature*Kbar/(gamma-1)

def Flux_kin(velocity,density,Kbar):
    return 0.5* velocity**3 *density

def Flux_ion(velocity,density,temperature,Z):
    A = periodictable.elements[Z].mass
    #velocity in m/s, density in kg/m3 and Temperature in K
    return velocity*density*energy1(density,temperature,Z)/(A*mp) 

def Flux_pressure(velocity,density,temperature,Kbar):
    return velocity*density*temperature*Kbar

def P_rad(factor,temperature):
    return (1/3)*factor*ar*temperature**4

def Flux_P_rad(factor,temperature,velocity):
    return velocity * P_rad(factor,temperature)

def E_rad(factor,temperature):
    return factor*ar*temperature**4

def Flux_E_rad(factor,temperature,velocity):
    return velocity * E_rad(factor,temperature)

def F_rad(factor,temperature):
    return 2*factor*sigma*temperature**4

def P_mag(B):
    return B**2 / (2*mu0)

def Energy_B(B):
    return B**2 / (mu0)

def Flux_mag(velocity,B):
    return velocity*Energy_B(B)

def Momentum_B(velocity,B):
    return velocity*B
#%%

def u1_mhd_rad(u0,rho0,T0,B0):
    va = Alfven_vel(B0,rho0)
    alpha = 1 + np.sqrt(1 + (8 * u0**2 / va**2))
    u1_th = ((va**2) / (4 * u0)) * (alpha)
    return u1_th


    
    

def rho1_mhd_rad(u0,rho0,T0,B0):
    
    va = Alfven_vel(B0,rho0)
    alpha = 1 + np.sqrt(1 + (8 * u0**2 / va**2))

    rho1_th = ((4 * rho0 * u0**2) / (va**2)) * (alpha)**(-1)
    return rho1_th

def T1_mhd_rad(u0,rho0,T0,B0):
    va = Alfven_vel(B0,rho0)
    alpha = 1 + np.sqrt(1 + (8 * u0**2 / va**2))

    T1_th = (rho0 * u0)**(1/4) / (sigma)**(1/4) *(va**2 - (4 * u0**2) / alpha + 
         (u0**2 / 2) * (1 - va**4 / (16 * u0**4) * alpha**2))**(1/4)

    return T1_th
def B1_mhd_rad(u0,rho0,T0,B0):
    va = Alfven_vel(B0,rho0)
    alpha = 1 + np.sqrt(1 + (8 * u0**2 / va**2))
    B1_th = ((4 * B0 * u0**2)) / (va**2 ) * (alpha)**(-1)
    return B1_th
#%%
def T1_mhd_radD(u0,rho0,T0,B0):
    va = Alfven_vel(B0,rho0)
    M = u0/va
    T1 = (rho0* u0**3 / (4*sigma))**(0.25) * (1 - 1/(np.sqrt(2) * M))**(0.25)
    return T1
def B1_mhd_radD(u0,rho0,T0,B0,Z,deg): #deg = ionization guess
    A = periodictable.elements[Z].mass
    va = Alfven_vel(B0,rho0)
    M = u0/va
    k_ = constants.k * (1+deg)/(A*mp)
    a = k_**4  * M**12 * (2+M**2)*mu0**2 * rho0**3 / (sigma*u0) 
    B1 = (-2**(3/4)* a**(1/4) +np.sqrt(4 * M**2 *(1+ 2* M**2) * u0**2 * mu0*rho0 + 2*np.sqrt(2) * np.sqrt(a)))/(2*M**2)
    return B1
def B1_mhd_radD2(u0,rho0,T0,B0):
    va = Alfven_vel(B0,rho0)
    M = u0/va
    B1 = B0*(np.sqrt(1+2*M**2))
    return B1
def u1_mhd_radD(u0,rho0,T0,B0,Z,deg):
    B1 = B1_mhd_radD(u0,rho0,T0,B0,Z,deg)
    u1 = u0 * B0/B1
    return u1

def u1_mhd_radD2(u0,rho0,T0,B0):
    va = Alfven_vel(B0,rho0)
    M = u0/va
    u1 = u0/(np.sqrt(1+2*M**2))
    return u1


def rho1_mhd_radD(u0,rho0,T0,B0,Z,deg):
    u1 = u1_mhd_radD(u0,rho0,T0,B0,Z,deg)
    rho1 = u0 * rho0/u1
    return rho1
def rho1_mhd_radD2(u0,rho0,T0,B0):
    va = Alfven_vel(B0,rho0)
    M = u0/va
    rho1 = rho0*(np.sqrt(1+2*M**2))
    return rho1
 #%%
def T1_mhd_rad_diff(u_0,rho_0,T0,B0):
    va = Alfven_vel(B0, rho_0)
    numerator = (32 * va**4 * u_0**4 +
             192 * u_0**8 +
             va**8 * (1 + np.sqrt(1 + (8 * u_0**2) / va**2)) +
             2 * va**6 * u_0**2 * (7 + 5 * np.sqrt(1 + (8 * u_0**2) / va**2)) -
             8 * va**2 * u_0**6 * (13 + 7 * np.sqrt(1 + (8 * u_0**2) / va**2))) * (u_0 * rho_0)**(1/4)
    
    denominator = (va**4 * sigma**(1/4) * u_0**3 * np.sqrt(1 + (8 * u_0**2) / va**2) *
               (1 + np.sqrt(1 + (8 * u_0**2) / va**2))**3 *
               (-((2 * va**4) / u_0**2) +
                (8 * u_0**2 * (-7 + np.sqrt(1 + (8 * u_0**2) / va**2))) /
                (1 + np.sqrt(1 + (8 * u_0**2) / va**2)) +
                (4 * va**2 * (1 + 3 * np.sqrt(1 + (8 * u_0**2) / va**2))) /
                (1 + np.sqrt(1 + (8 * u_0**2) / va**2)))**(3/4))
    expression = numerator / denominator
    return  expression 
#%%
#%%
def t1_rad(u0,rho0):
    return (rho0 * u0**3 / (4*sigma) )**(1/4)
#%%
def rho1_rad(u0,rho0,Z):
    A = periodictable.elements[Z].mass
    T1 = t1_rad(u0,rho0)
    def rho(x):
        return rho0 *u0**2 - k*(1+  degio(x, T1, Z))*x*T1/(A*mp)
    rho1 = fsolve(rho, 3*rho0)
    print('you are using a semi-analytical model to calculate rho1. Your rest is '+str(rho(rho1)))

    return rho1[0]
#%%
def u1_rad(u0,rho0,Z):
     rho1 = rho1_rad(u0,rho0,Z)
     u1 = u0*rho0/rho1
     return u1
def B1_rad():
    return 0
#%%
def u1_hydroMag(u0,rho0,T0,B0,Z,gamma):
    va = Alfven_vel(B0,rho0)
    element = periodictable.elements[Z]
    a = element.mass
    kc = k/(a*mp)
    cs = kc*gamma*T0
    M_acus = u0/cs
    Ma = u0/va
    D = (gamma-1) + 2* M_acus**(-2) + gamma * Ma**(-2)
    num = D + np.sqrt(D**2 + 4* Ma**(-2) * (gamma-1)*(2-gamma))
    den  = 2*(gamma+1)
    u1 = u0 * num/den
    return u1
def rho1_hydroMag(u0,rho0,T0,B0,Z,gamma):
    u1 = u1_hydroMag(u0,rho0,T0,B0,Z,gamma)
    rho1 = rho0 * u0/u1
    return rho1 
def B1_hydroMag(u0,rho0,T0,B0,Z,gamma):
    u1 = u1_hydroMag(u0,rho0,T0,B0,Z,gamma)
    B1 = B0 * u0/u1
    return B1
def T1_hydroMag(u0,rho0,T0,B0,Z,gamma):
   u1 = u1_hydroMag(u0,rho0,T0,B0,Z,gamma)
   B1 = B1_hydroMag(u0,rho0,T0,B0,Z,gamma)
   rho1 = rho1_hydroMag(u0,rho0,T0,B0,Z,gamma)
   x = 0.5*rho0* u0**3 + (u0* B0**2 / mu0) - 0.5*rho1* u1**3 - (u1* B1**2 / mu0)
   T1 = (x/sigma)**(1/4)
   return T1
#%%
def cs1_hydroMag(u0,rho0,T0,B0,Z,gamma):
    T1 = T1_hydroMag(u0,rho0,T0,B0,Z,gamma)
    rho1 = rho1_hydroMag(u0,rho0,T0,B0,Z,gamma)
    deg = degio(rho1, T1, Z)
    element = periodictable.elements[Z]
    a = element.mass
    return np.sqrt(gamma * k * (1+deg)*T1/(a*mp))
#%%
def Boltzmann(T1,rho1,rho0,u0,Z,gamma):
    A = periodictable.elements[Z].mass
    B = gamma*(1+degio(rho1, T1, Z)) * k*rho0*u0/((gamma-1)*A*mp*sigma* T1**3)

    return B
#%%
def Mihalas(T1,rho1,rho0,u0,Z,gamma):
    B = Boltzmann(T1,rho1,rho0,u0,Z,gamma)
    R = c*B/(4*gamma*u0)
    return R
#%%
def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx
#%%
def RosselandPath(rho1,T1):
    #T in K
    #rho in kg/m3
    
    # the formula by Drake shoudl be in eV and in g/cm3 so we transform 
    
    T1 = T1*K2eV
    rho1 = rho1*km3_to_gcm3
    xr = 2* 10**(8) * T1**(-2) * rho1 #in cm-1
    l = 1/xr #in cm 
    l = l* 10**(-2) #in meter, SI
    return l

#%%END