#!/usr/bin/env python3

# --- OVERVIEW ---
"""
PHY4006 – Q2(b) Non-thermal electron power from HXR spectra

Pipeline:
1) Infer flare parameters from student number
2) Load photon spectrum CSV
3) Produce diagnostic plots:
   - full photon spectrum
   - photon index vs lower fit energy (stability scan)
4) Pause for human inspection
5) Request physically motivated inputs
6) Compute non-thermal power and save results

This design enforces transparency and reproducibility.
"""

# --- LIBRARY IMPORTS ---
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --- CONFIG ---
E_FIT_GRID_KEV = [20.0, 25.0, 30.0]
EC_GRID_KEV = [15.0, 20.0, 25.0]
FIDUCIAL_E_FIT_MIN = 25.0
FIDUCIAL_EC = 20.0

# upper bound to reduce noise-dominated tail contamination
FIDUCIAL_E_FIT_MAX = 200.0          # keV (reasonable default from spectrum)
E_FIT_MAX_GRID_KEV = [150.0, 200.0]


# Assignment-defined mapping
LAST_DIGIT_TO_EVENT = {
    0: ("16-Oct-2010", 9.5e34, 420.0),
    6: ("16-Oct-2010", 9.5e34, 420.0),

    1: ("03-Jun-2012", 2.0e32, 540.0),
    4: ("03-Jun-2012", 2.0e32, 540.0),

    2: ("13-May-2005", 5.0e32, 2040.0),
    3: ("13-May-2005", 5.0e32, 2040.0),

    5: ("19-Jan-2005", 1.9e31, 600.0),
    7: ("19-Jan-2005", 1.9e31, 600.0),

    8: ("20-Jan-2005", 2.1e34, 3000.0),
    9: ("20-Jan-2005", 2.1e34, 3000.0),
}


# --- HELPERS ---
def last_digit(student_number: str) -> int:
    digits = re.findall(r"\d", student_number)
    if not digits:
        raise ValueError("Student number must contain digits.")
    return int(digits[-1])

def load_spectrum(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    required = {"Energy (keV)", "Photon_Flux (ph/s/cm^2/keV)"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV missing required columns: {required}. Found: {set(df.columns)}")

    df = df.rename(columns={
        "Energy (keV)": "E_keV",
        "Photon_Flux (ph/s/cm^2/keV)": "I"
    })
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["E_keV", "I"])
    df = df[df["I"] > 0].sort_values("E_keV").reset_index(drop=True)
    return df

def fit_gamma(E, I):
    x = np.log10(E)
    y = np.log10(I)
    m, _ = np.polyfit(x, y, 1)
    return -m

def compute_pnth(C, gamma, Ec):
    delta = gamma - 1.5
    if delta <= 2:
        return np.nan, delta
    Pnth = C * (Ec ** (2 - delta)) / (delta - 2)
    return Pnth, delta

def window(df: pd.DataFrame, Emin: float, Emax: float) -> pd.DataFrame:
    sub = df[(df["E_keV"] >= Emin) & (df["E_keV"] <= Emax)]
    return sub


# --- Main ---
student_number = input("Enter student number: ").strip()
d = last_digit(student_number)

if d not in LAST_DIGIT_TO_EVENT:
    raise SystemExit(f"Last digit {d} not configured in LAST_DIGIT_TO_EVENT.")

event_name, C, duration_s = LAST_DIGIT_TO_EVENT[d]

tag = f"{event_name}_digit{d}"

print(f"\nAssigned flare: {event_name}")
print(f"C = {C:.3e} erg keV^-1 s^-1")
print(f"Duration = {duration_s:.0f} s")

csv_path = input("\nEnter path to photon spectrum CSV: ").strip()
df = load_spectrum(csv_path)

outdir = Path("outputs")
outdir.mkdir(exist_ok=True)


# -- Stage 1: Diagnostic plots --

# Full spectrum
plt.figure()
plt.loglog(df["E_keV"], df["I"], marker="o", linestyle="None")
plt.xlabel("Photon energy E (keV)")
plt.ylabel(r"Photon flux $I(E)$ (ph s$^{-1}$ cm$^{-2}$ keV$^{-1}$)")
plt.title(f"{event_name}: Full photon spectrum")
plt.tight_layout()
plt.savefig(outdir / f"{tag}_spectrum.png", dpi=300)
plt.close()

# Photon index stability
Emins = np.arange(8, 41, 2)
gammas = []

for Emin in Emins:
    sub = window(df, Emin, FIDUCIAL_E_FIT_MAX)
    if len(sub) < 6:
        gammas.append(np.nan)
    else:
        gammas.append(fit_gamma(sub["E_keV"], sub["I"]))

plt.figure()
plt.plot(Emins, gammas, marker="o")
plt.xlabel("Lower fit energy $E_{\\min}$ (keV)")
plt.ylabel("Photon index $\\gamma$")
plt.title(f"{event_name}: Photon index stability")
plt.grid(True)
plt.tight_layout()
plt.savefig(outdir / f"{tag}_gamma_stability.png", dpi=300)
plt.close()

print("\nDiagnostic plots saved in ./outputs/")
print("Inspect these before proceeding.")

input("\nPress ENTER after inspection to continue...")


# -- Stage 2a --
print("\nRunning sensitivity grid...")
grid_rows = []

for Emin in E_FIT_GRID_KEV:
    sub = window(df, Emin, FIDUCIAL_E_FIT_MAX)
    if len(sub) < 6:
        gamma = np.nan
        Pnth_vals = {Ec: np.nan for Ec in EC_GRID_KEV}
        delta_vals = {Ec: np.nan for Ec in EC_GRID_KEV}
    else:
        gamma = fit_gamma(sub["E_keV"], sub["I"])
        Pnth_vals = {}
        delta_vals = {}
        for Ec in EC_GRID_KEV:
            Pnth, delta = compute_pnth(C, gamma, Ec)
            Pnth_vals[Ec] = Pnth
            delta_vals[Ec] = delta

    for Ec in EC_GRID_KEV:
        grid_rows.append({
            "E_fit_min_keV": Emin,
            "Ec_keV": Ec,
            "gamma": gamma,
            "delta": delta_vals[Ec],
            "Pnth_erg_per_s": Pnth_vals[Ec],
        })

grid_df = pd.DataFrame(grid_rows)

# Save grid to CSV
grid_path = outdir / f"{tag}_Q2b_sensitivity_grid.csv"
grid_df.to_csv(grid_path, index=False)

# Fiducial + range
P_min = np.nanmin(grid_df["Pnth_erg_per_s"].values)
P_max = np.nanmax(grid_df["Pnth_erg_per_s"].values)

print(f"Grid saved: {grid_path}")
print(f"Sensitivity range over grid (systematic): [{P_min:.3e}, {P_max:.3e}] erg/s")

fid = grid_df[(grid_df["E_fit_min_keV"] == FIDUCIAL_E_FIT_MIN) & (grid_df["Ec_keV"] == FIDUCIAL_EC)]
if fid.empty or np.isnan(fid["Pnth_erg_per_s"].values[0]):
    print("WARNING: Fiducial Pnth is NaN/undefined (likely delta<=2). Consider different fiducial choices.")
else:
    P_fid = float(fid["Pnth_erg_per_s"].values[0])
    print(f"Fiducial (Emin={FIDUCIAL_E_FIT_MIN:g} keV, Ec={FIDUCIAL_EC:g} keV): Pnth = {P_fid:.3e} erg/s")


# -- Stage 2b: Human decisions --
use_fid = input(
    "\nUse fiducial fit values "
    f"(Emin={FIDUCIAL_E_FIT_MIN:g} keV, "
    f"Emax={FIDUCIAL_E_FIT_MAX:g} keV, "
    f"Ec={FIDUCIAL_EC:g} keV)? [Y/n]: "
).strip().lower()
use_fid = use_fid if use_fid in ("", "y", "yes", "n", "no") else ""

if use_fid in ("", "y", "yes"):
    E_fit_min, Ec, E_fit_max = FIDUCIAL_E_FIT_MIN, FIDUCIAL_EC, FIDUCIAL_E_FIT_MAX
else:
    E_fit_min = float(input("Enter lower energy for non-thermal photon fit E_fit_min [keV]: "))
    E_fit_max = float(input("Enter upper energy for non-thermal photon fit E_fit_max [keV]: "))
    Ec = float(input("Enter assumed electron low-energy cutoff Ec [keV]: "))

# -- Stage 3: Calculation --
fit_df = window(df, E_fit_min, E_fit_max)
gamma = fit_gamma(fit_df["E_keV"], fit_df["I"])
delta = gamma - 1.5

if delta <= 2:
    raise ValueError("delta <= 2: non-thermal power diverges. Revise E_fit_min or model.")

Pnth = C * (Ec ** (2 - delta)) / (delta - 2)

results = {
    "student_number": student_number,
    "last_digit": d,
    "event_name": event_name,
    "C_erg_per_keV_per_s": C,
    "duration_s": duration_s,
    "E_fit_min_keV": E_fit_min,
    "E_fit_max_keV": E_fit_max,
    "Ec_keV": Ec,
    "gamma": gamma,
    "delta": delta,
    "Pnth_erg_per_s": Pnth,
    "Enth_erg": Pnth * duration_s,
}

json_path = outdir / f"{tag}_Q2b_results.json"
with open(json_path, "w") as f:
    json.dump(results, f, indent=2)

print(f"\nSaved results JSON: {json_path}")

print("\n--- Results ---")
print(f"gamma = {gamma:.3f}")
print(f"delta = {delta:.3f}")
print(f"P_nth = {Pnth:.3e} erg s^-1")
print(f"E_nth = {Pnth * duration_s:.3e} erg")
