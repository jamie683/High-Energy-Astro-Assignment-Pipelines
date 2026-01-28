# High-Energy Astrophysics Analysis Pipelines

This repository contains reproducible Python pipelines developed for the module **PHY4006 – High Energy Astrophysics**. The code was used to generate all numerical results, plots, and uncertainty estimates presented in the associated coursework submission.

## Overview

The repository includes two independent analysis pipelines:
- Thermal X-ray spectral analysis of galaxy clusters using optically thin bremsstrahlung models.
- Non-thermal hard X-ray spectral analysis of solar flares, including electron energetics and sensitivity studies.

Both pipelines are designed to be modular, transparent, and reproducible, with diagnostic plots and machine-readable outputs.

## Contents

- `Q1-Pipeline.py`  
  Thermal bremsstrahlung fitting of galaxy cluster X-ray spectra.  
  Used to infer intracluster medium temperature, emitting volume, and gas mass with uncertainty propagation.

- `Q2-Pipeline.py`  
  Non-thermal hard X-ray flare analysis using thick-target bremsstrahlung models.  
  Used to determine photon and electron spectral indices, non-thermal electron power, total energy, and sensitivity to modelling assumptions.

## Usage

The pipelines are executed from the command line and prompt the user for the required student number or analysis parameters. Input data are read from provided CSV or Excel files. Each pipeline automatically generates:
- Diagnostic plots (PNG)
- Numerical results saved to CSV or JSON files

No manual intervention is required once the analysis parameters are selected.

## Reproducibility

All results presented in **Q1(a), Q1(b), Q2(b)(i), and Q2(b)(ii)** of the coursework were generated using **version v1.0.0** of this repository.

## Notes

These pipelines were written for academic use as part of a university assessment but are general enough to be adapted for similar high-energy astrophysical datasets.
