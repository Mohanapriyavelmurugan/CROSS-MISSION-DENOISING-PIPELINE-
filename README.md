# Cross-Mission Hyperspectral Denoising Pipeline

An automated, scientifically rigorous, end-to-end hyperspectral data processing pipeline for **M³ (Moon Mineralogy Mapper)** and **CRISM (Compact Reconnaissance Imaging Spectrometer for Mars)** planetary datasets.

## Overview

This pipeline integrates physics-based noise correction with a novel ML-based denoising architecture (PLASMA-VAE) to ensure high-fidelity mineralogical feature preservation for mission planning and resource exploration.

## Architecture

```
Stage 0: Data Ingestion (M³ HDR / CRISM PDS3)
         ↓
Stage 1: Noise Characterization (Decision Gate)
         ↓
Stage 2: Physics-Based Corrections (CONDITIONAL)
  ├── 2a: Spectral Smile Correction
  ├── 2b: Atmospheric CO₂ + Dust Removal [CRISM only]
  ├── 2c: Thermal Residual Subtraction
  └── 2d: Spectral Spike Removal
         ↓
Inter-Stage B: Physics Quality Check
         ↓
Stage 3: ML-Based Denoising (CONDITIONAL)
  ├── 3a: CNN Destriper (DnCNN) — Spatial Stripe Removal
  └── 3b: PLASMA-VAE — 1D Spectral Autoencoder (Gaussian + Shot Noise)
         ↓
Inter-Stage C: Denoising Quality Check (SNR + Mineral Feature Verification)
         ↓
Output: Clean Denoised Hypercube (.npy) + Noise Report (.md)
```

## Key Features

- **Sensor-Agnostic Loading:** Auto-detects M³ (ENVI format) and CRISM (PDS3 raw) files via native parsers
- **Conditional Execution:** Physics and ML corrections only trigger when specific noise is detected
- **Novel PLASMA-VAE Architecture:**
  - Sensor-asymmetric topologies (M³: 85→64 latent, CRISM: 544→128 latent)
  - HSCL (Heteroscedastic Sensor-Calibrated Loss) weighting
  - AAAM (Absorption-Aware Attention Masking)
- **Smart Output Routing:** Results auto-saved to the Scene folder containing the input data
- **CLI Support:** Run multiple sensors simultaneously from command line

## Usage

### Run the pipeline on a new scene:
```bash
# Single sensor
python -m src.core.orchestrator --m3 "path/to/M3_FILE_RFL.HDR"
python -m src.core.orchestrator --crism "path/to/crism_file_trr3.lbl"

# Both sensors simultaneously
python -m src.core.orchestrator \
  --m3 "D:/Data/Scene 1/M3/M3G20081118T222604_V01_RFL.HDR" \
  --crism "D:/Data/Scene 1/CRISM/frt000027e2_01_if156l_trr3.lbl"
```

### Outputs
All results are saved automatically to `<Scene Folder>/Outputs/`:
- `<filename>_noise_report.md` — Stage 1 Decision Gate report
- `<filename>_DENOISED.npy` — Final clean 3D hypercube array

## Project Structure

```
hyperspectral_pipeline/
├── src/
│   ├── core/
│   │   ├── orchestrator.py       # Master pipeline controller
│   │   ├── cube.py               # HyperCube dataclass
│   │   ├── interstage_b.py       # Physics quality gate
│   │   └── interstage_c.py       # ML denoising quality gate
│   ├── stage0_io/
│   │   └── loader.py             # M3 + CRISM data loaders
│   ├── stage1_noise/
│   │   └── profiler.py           # Noise characterization (7 noise types)
│   ├── stage2_physics/
│   │   ├── corrector.py          # Physics correction router
│   │   ├── smile_correction.py   # Stage 2a
│   │   ├── atm_correction.py     # Stage 2b
│   │   ├── thermal_correction.py # Stage 2c
│   │   └── despiker.py           # Stage 2d
│   └── stage3_ml/
│       ├── ml_router.py          # ML denoising router
│       ├── cnn_destriper.py      # DnCNN spatial destriper
│       └── plasma_vae.py         # PLASMA-VAE spectral autoencoder
├── .gitignore
├── requirements.txt
└── README.md
```

## Requirements

```
numpy
scipy
torch
spectral
```

## Supported Sensors

| Sensor | Format | Bands | Spatial Resolution |
|--------|--------|-------|-------------------|
| M³ (Chandrayaan-1) | ENVI (.HDR + .IMG) | 85 | ~140 m/pixel |
| CRISM (MRO) | PDS3 (.LBL + .IMG) | 438–544 | ~18 m/pixel |

## Scientific Context

This pipeline is designed for planetary mineral analysis supporting:
- **Lunar mineralogy:** Identifying Olivine, Pyroxene, Anorthosite in M³ data
- **Mars mineralogy:** Identifying Phyllosilicates, Carbonates, Sulfates in CRISM data
