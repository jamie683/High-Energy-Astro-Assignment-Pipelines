#!/usr/bin/env python3

# --- OVERVIEW ---
"""
PHY4006 Assignment Q1(a,b): Cluster temperature + gas mass from thermal bremsstrahlung

Reads cluster-data.xlsx, selects cluster from student number last digit, fits:
    ln(F_nu) = a + m E_keV
=> m = -1/(kT_keV)

Then uses thermal bremsstrahlung emissivity (SI units, g_ff~1):
    ε_ν = 6.8e-51 Z^2 T^{-1/2} n_e n_i exp(-hν/kT)   [W m^-3 Hz^-1]
For fully ionised hydrogen: Z=1, n_e=n_i=n.

Observed luminosity per Hz:
    L_ν = 4π D^2 F_ν

Model:
    L_ν(E) = ε_ν(E) * V
Solve for V (weighted LS), then mass:
    M = n m_p V

Assumes flux uncertainties ~20% (fractional), per assignment brief.

Outputs:
- kT, T with 1σ
- emitting volume V with 1σ
- gas mass in kg and solar masses with 1σ
- saves plots + JSON in outputs/

"""

# --- LIBRARY IMPORTS ---
from __future__ import annotations
import json
import re
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --- CONSTANTS ---
EXCEL_PATH_DEFAULT = "cluster-data.xlsx"
FRAC_FLUX_UNC = 0.20

KEV_TO_K = 1.160e7                   # 1 keV ≈ 1.160×10^7 K
MPC_TO_M = 3.085677581e22            # m
M_P = 1.67262192369e-27              # kg
M_SUN = 1.98847e30                   # kg

# Thermal bremsstrahlung emissivity coefficient (SI), from lecture notes
# ε_ν = C_FF * Z^2 * T^{-1/2} * n_e n_i * exp(-hν/kT)  [W m^-3 Hz^-1]
C_FF = 6.8e-51

LAST_DIGIT_TO_CLUSTER = {
    0: 1, 6: 1,
    1: 2, 4: 2,
    2: 3, 3: 3,
    5: 4, 7: 4,
    8: 5, 9: 5,
}


# --- UTILITIES ---
def student_to_cluster(student_number: str) -> int:
    digits = re.findall(r"\d", student_number)
    if not digits:
        raise ValueError("Student number must contain at least one digit.")
    last = int(digits[-1])
    if last not in LAST_DIGIT_TO_CLUSTER:
        raise ValueError(f"Unexpected last digit: {last}")
    return LAST_DIGIT_TO_CLUSTER[last]

def parse_distance_mpc(sheet_df: pd.DataFrame) -> float:
    """
    In cluster-data.xlsx, distance is in cell A2 like: 'Distance = 380 Mpc'
    with header=None reading.
    """
    cell = sheet_df.iloc[1, 0]
    if not isinstance(cell, str):
        raise ValueError("Distance cell did not read as a string (row 2, col A).")
    m = re.search(r"Distance\s*=\s*([0-9.]+)\s*Mpc", cell)
    if not m:
        raise ValueError(f"Could not parse distance from: {cell!r}")
    return float(m.group(1))

def extract_energy_flux(sheet_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Data are in col A (keV) and col B (Flux), with labels above.
    Coerce numeric and drop non-numeric rows.
    """
    E = pd.to_numeric(sheet_df.iloc[:, 0], errors="coerce")
    F = pd.to_numeric(sheet_df.iloc[:, 1], errors="coerce")
    mask = np.isfinite(E) & np.isfinite(F) & (F > 0)
    E = E[mask].to_numpy(float)
    F = F[mask].to_numpy(float)
    if E.size < 3:
        raise ValueError("Not enough valid data points found.")
    idx = np.argsort(E)
    return E[idx], F[idx]

def weighted_linear_fit(x: np.ndarray, y: np.ndarray, sigma_y: np.ndarray) -> Tuple[float, float, np.ndarray]:
    """
    Weighted LS for y = a + m x.
    Returns m, a, cov([m,a]).
    """
    w = 1.0 / (sigma_y**2)
    X = np.column_stack([x, np.ones_like(x)])  # [x, 1]
    XT_W = X.T * w
    cov = np.linalg.inv(XT_W @ X)
    beta = cov @ (XT_W @ y)
    m, a = float(beta[0]), float(beta[1])
    return m, a, cov



# --- Q1(a): TEMPERATURE ---
def fit_temperature(E_keV: np.ndarray, F: np.ndarray) -> Dict[str, float]:
    lnF = np.log(F)
    sigma_lnF = np.full_like(lnF, FRAC_FLUX_UNC, dtype=float)  # σ(lnF) ≈ σF/F

    m, a, cov = weighted_linear_fit(E_keV, lnF, sigma_lnF)
    sigma_m = float(np.sqrt(cov[0, 0]))
    sigma_a = float(np.sqrt(cov[1, 1]))

    # kT_keV = -1/m ; propagate dkT = (σm / m^2)
    kT_keV = -1.0 / m
    sigma_kT_keV = sigma_m / (m * m)

    T_K = kT_keV * KEV_TO_K
    sigma_T_K = sigma_kT_keV * KEV_TO_K

    model = a + m * E_keV
    chi2 = float(np.sum(((lnF - model) / sigma_lnF) ** 2))
    dof = max(int(E_keV.size - 2), 1)
    red_chi2 = chi2 / dof

    return {
        "m_keV_inv": m,
        "sigma_m_keV_inv": sigma_m,
        "a": a,
        "sigma_a": sigma_a,
        "kT_keV": float(kT_keV),
        "sigma_kT_keV": float(sigma_kT_keV),
        "T_K": float(T_K),
        "sigma_T_K": float(sigma_T_K),
        "chi2_a": chi2,
        "dof_a": float(dof),
        "reduced_chi2_a": float(red_chi2),
    }

def plot_lnF_fit(E_keV: np.ndarray, F: np.ndarray, fit: Dict[str, float], outpath: Path, title: str) -> None:
    lnF = np.log(F)
    sigma_lnF = np.full_like(lnF, FRAC_FLUX_UNC, dtype=float)
    m, a = fit["m_keV_inv"], fit["a"]

    plt.figure()
    plt.errorbar(E_keV, lnF, yerr=sigma_lnF, fmt="o", capsize=3)
    plt.plot(E_keV, a + m * E_keV)
    plt.xlabel("Photon energy E (keV)")
    plt.ylabel("ln Flux ln(Fν)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()



# --- Q1(b): VOLUME + MASS ---
def brems_emissivity_nu(E_keV: np.ndarray, T_K: float, kT_keV: float, n_m3: float) -> np.ndarray:
    """
    ε_ν(E) = C_FF * T^{-1/2} * n^2 * exp(-E/kT)  [W m^-3 Hz^-1]
    for fully ionised H and g_ff≈1.
    """
    return C_FF * (T_K ** -0.5) * (n_m3 ** 2) * np.exp(-E_keV / kT_keV)

def fit_volume_and_mass(
    E_keV: np.ndarray,
    F: np.ndarray,
    D_mpc: float,
    T_K: float,
    kT_keV: float,
    n_m3: float,
) -> Dict[str, float]:
    D_m = D_mpc * MPC_TO_M
    L = 4.0 * np.pi * (D_m ** 2) * F
    sigma_L = 4.0 * np.pi * (D_m ** 2) * (FRAC_FLUX_UNC * F)

    eps = brems_emissivity_nu(E_keV, T_K=T_K, kT_keV=kT_keV, n_m3=n_m3)

    # Weighted LS for L = eps * V (through origin)
    w = 1.0 / (sigma_L ** 2)
    denom = np.sum(w * eps * eps)
    numer = np.sum(w * eps * L)

    V = numer / denom
    sigma_V = np.sqrt(1.0 / denom)

    M_kg = n_m3 * M_P * V
    sigma_M_kg = n_m3 * M_P * sigma_V

    M_sun = M_kg / M_SUN
    sigma_M_sun = sigma_M_kg / M_SUN

    # goodness-of-fit
    model = eps * V
    chi2 = float(np.sum(((L - model) / sigma_L) ** 2))
    dof = max(int(E_keV.size - 1), 1)  # one fitted param
    red_chi2 = chi2 / dof

    return {
        "distance_mpc": float(D_mpc),
        "distance_m": float(D_m),
        "n_m3": float(n_m3),
        "V_m3": float(V),
        "sigma_V_m3": float(sigma_V),
        "M_kg": float(M_kg),
        "sigma_M_kg": float(sigma_M_kg),
        "M_sun": float(M_sun),
        "sigma_M_sun": float(sigma_M_sun),
        "chi2_b": chi2,
        "dof_b": float(dof),
        "reduced_chi2_b": float(red_chi2),
    }

def plot_Lnu_fit(E_keV: np.ndarray, F: np.ndarray, D_mpc: float, volfit: Dict[str, float], Tfit: Dict[str, float], outpath: Path, title: str) -> None:
    D_m = D_mpc * MPC_TO_M
    L = 4.0 * np.pi * (D_m ** 2) * F
    sigma_L = 4.0 * np.pi * (D_m ** 2) * (FRAC_FLUX_UNC * F)

    kT_keV = Tfit["kT_keV"]
    T_K = Tfit["T_K"]
    n_m3 = volfit["n_m3"]
    V = volfit["V_m3"]

    eps = brems_emissivity_nu(E_keV, T_K=T_K, kT_keV=kT_keV, n_m3=n_m3)
    model = eps * V

    plt.figure()
    plt.errorbar(E_keV, L, yerr=sigma_L, fmt="o", capsize=3)
    plt.plot(E_keV, model)
    plt.xlabel("Photon energy E (keV)")
    plt.ylabel("Luminosity Lν (W / Hz)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()



# --- MAIN ---
def main():
    excel_path = input(f"Excel path [{EXCEL_PATH_DEFAULT}]: ").strip() or EXCEL_PATH_DEFAULT
    student_number = input("Enter your student number: ").strip()

    # Density: assignment gives a fixed value; default to 1e3 m^-3
    n_str = input("Assumed ion density n_i in m^-3 [1e3]: ").strip() or "1e3"
    n_m3 = float(n_str)

    cluster_id = student_to_cluster(student_number)
    sheet_name = f"cluster {cluster_id}"

    sheet_df = pd.read_excel(excel_path, sheet_name=sheet_name, header=None, engine="openpyxl")
    D_mpc = parse_distance_mpc(sheet_df)
    E_keV, F = extract_energy_flux(sheet_df)

    # Q1(a)
    Tfit = fit_temperature(E_keV, F)

    # Q1(b)
    volfit = fit_volume_and_mass(
        E_keV=E_keV,
        F=F,
        D_mpc=D_mpc,
        T_K=Tfit["T_K"],
        kT_keV=Tfit["kT_keV"],
        n_m3=n_m3,
    )

    print(f"\nSelected: {sheet_name} (Distance = {D_mpc:.6g} Mpc)")
    print("\n--- Q1(a) Temperature from ln(Fν) vs E ---")
    print(f"kT = {Tfit['kT_keV']:.3g} ± {Tfit['sigma_kT_keV']:.2g} keV")
    print(f"T  = {Tfit['T_K']:.3g} ± {Tfit['sigma_T_K']:.2g} K")
    print(f"reduced chi^2(a) = {Tfit['reduced_chi2_a']:.3g}")

    print("\n--- Q1(b) Emitting volume + gas mass (thermal bremsstrahlung normalisation) ---")
    print(f"n   = {n_m3:.3g} m^-3")
    print(f"V   = {volfit['V_m3']:.3g} ± {volfit['sigma_V_m3']:.2g} m^3")
    print(f"M   = {volfit['M_kg']:.3g} ± {volfit['sigma_M_kg']:.2g} kg")
    print(f"M   = {volfit['M_sun']:.3g} ± {volfit['sigma_M_sun']:.2g} M_sun")
    print(f"reduced chi^2(b) = {volfit['reduced_chi2_b']:.3g}")

    outdir = Path("outputs")
    outdir.mkdir(exist_ok=True)

    plot_a = outdir / f"{sheet_name.replace(' ', '_')}_lnF_fit.png"
    plot_lnF_fit(E_keV, F, Tfit, plot_a, title=f"{sheet_name}: ln(Fν) vs E (weighted fit)")

    plot_b = outdir / f"{sheet_name.replace(' ', '_')}_Lnu_fit.png"
    plot_Lnu_fit(E_keV, F, D_mpc, volfit, Tfit, plot_b, title=f"{sheet_name}: Lν vs E (brems normalisation fit)")

    json_path = outdir / f"{sheet_name.replace(' ', '_')}_q1ab_results.json"
    payload = {
        "student_number": student_number,
        "cluster_id": cluster_id,
        "sheet_name": sheet_name,
        "E_keV": E_keV.tolist(),
        "F_J_m2_s_Hz": F.tolist(),
        "assumed_frac_flux_unc": FRAC_FLUX_UNC,
        "q1a_temperature_fit": Tfit,
        "q1b_volume_mass_fit": volfit,
        "notes": {
            "emissivity_model": "epsilon_nu = 6.8e-51 * T^-1/2 * n^2 * exp(-E/kT) [W m^-3 Hz^-1], Z=1, gff~1",
            "luminosity_relation": "L_nu = 4*pi*D^2*F_nu",
            "mass_model": "M = n_i * m_p * V (fully ionized hydrogen)",
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nSaved plot (a): {plot_a}")
    print(f"Saved plot (b): {plot_b}")
    print(f"Saved results:  {json_path}")


if __name__ == "__main__":
    main()

