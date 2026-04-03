import numpy as np
from src.core.cube import HyperCube

def subtract_planck_thermal(cube: HyperCube) -> HyperCube:
    """
    Stage 2c: Thermal Residual Subtraction
    Calculates the anomalous thermal emission upward slope (typically > 2.5um) 
    and subtracts a localized modeled baseline to isolate pure reflectance.
    """
    print(f"[Stage 2c] Executing Thermal Residual Subtraction on {cube.sensor} data...")
    
    data = np.copy(cube.data)
    waves = cube.wavelengths
    lines, samples, bands = data.shape
    
    # Identify the long-wavelength thermal tail (> 2.5 um)
    in_nm = np.nanmax(waves) > 100
    thermal_cutoff = 2500.0 if in_nm else 2.5
    
    thermal_bands = np.where(waves > thermal_cutoff)[0]
    
    if len(thermal_bands) < 3:
        print("           No significant thermal tail (>2.5um) found. Skipping.")
        return cube
        
    anchor_band = thermal_bands[0] - 1  # Band just before thermal onset
    
    corrected_spectra = 0
    
    # Process pixel by pixel
    for i in range(lines):
        for j in range(samples):
            spectrum = data[i, j, :]
            
            if np.isnan(spectrum[anchor_band]) or np.any(np.isnan(spectrum[thermal_bands])):
                continue
                
            # Model the anomalous tail. 
            # Thermal emission introduces an additive or multiplicative slope.
            # We fit a 1st order polynomial (line) to the tail and subtract it,
            # anchoring it smoothly to the cutoff band.
            x_tail = waves[thermal_bands]
            y_tail = spectrum[thermal_bands]
            
            try:
                # Calculate simple slope of the tail
                slope, intercept = np.polyfit(x_tail, y_tail, 1)
                
                # If slope is positive, we have thermal emission overriding reflectance
                if slope > 0:
                    # Create a baseline model that hinges perfectly at the anchor point
                    x_anchor = waves[anchor_band]
                    y_anchor = spectrum[anchor_band]
                    
                    # We subtract the excess thermal contribution relative to the anchor
                    # assuming reflectance should roughly maintain or trend downwards
                    thermal_model = slope * (x_tail - x_anchor)
                    
                    # Ensure we don't subtract below zero reflectance
                    corrected_tail = y_tail - thermal_model
                    corrected_tail = np.clip(corrected_tail, 0.0, None)
                    
                    data[i, j, thermal_bands] = corrected_tail
                    corrected_spectra += 1
            except Exception:
                pass
                
    cube.data = data
    cube.metadata['stage2_thermal_corrected'] = True
    print(f"           Subtracted thermal emission residuals from {corrected_spectra} pixels.")
    return cube
