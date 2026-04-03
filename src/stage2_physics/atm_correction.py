import numpy as np
from src.core.cube import HyperCube

def remove_atm_gases(cube: HyperCube) -> HyperCube:
    """
    Stage 2b: Atmospheric CO2 + Dust Correction
    Surgically flattens massive atmospheric gas absorption artifacts, primarily the CO2 
    triplet around 2.0 microns natively seen in CRISM datasets.
    """
    print(f"[Stage 2b] Executing Atmospheric Correction (CO2) on {cube.sensor} data...")
    
    if cube.sensor != 'CRISM':
        print(f"           [Bypass] Atmospheric correction is natively tailored for CRISM. Bypassing {cube.sensor}.")
        return cube
        
    data = np.copy(cube.data)
    waves = cube.wavelengths
    
    # Locate the 1.95 to 2.05 um CO2 Triplet zone
    # Note: CRISM waves can be in nanometers (1950 - 2050) or micrometers (1.95 - 2.05)
    in_nm = np.nanmax(waves) > 100
    target_min = 1950.0 if in_nm else 1.95
    target_max = 2050.0 if in_nm else 2.05
    
    co2_band_mask = (waves >= target_min) & (waves <= target_max)
    
    if not np.any(co2_band_mask):
        print("           No bands found within the 2.0um CO2 envelope. Skipping.")
        return cube
        
    # We find the shoulders just outside the CO2 envelope
    valid_indices = np.where(co2_band_mask)[0]
    left_shoulder = max(0, valid_indices[0] - 1)
    right_shoulder = min(len(waves) - 1, valid_indices[-1] + 1)
    
    # Perform a structural envelope interpolation pixel by pixel 
    # to bridge the gap and effectively 'remove' the atmosphere
    # without running a heavy radiative transfer model (like DISORT)
    lines, samples, _ = data.shape
    for i in range(lines):
        for j in range(samples):
            # Calculate the linear bridge across the CO2 gap
            y_left = data[i, j, left_shoulder]
            y_right = data[i, j, right_shoulder]
            
            if np.isnan(y_left) or np.isnan(y_right):
                continue
                
            x_left = waves[left_shoulder]
            x_right = waves[right_shoulder]
            
            # Interpolate for each band inside the masked CO2 region
            for b_idx in valid_indices:
                x_curr = waves[b_idx]
                # Linear interpolation
                interpolated_refl = y_left + (y_right - y_left) * ((x_curr - x_left) / (x_right - x_left))
                data[i, j, b_idx] = interpolated_refl
                
    cube.data = data
    cube.metadata['stage2_co2_corrected'] = True
    print(f"           CO2 triad envelope bridged across {len(valid_indices)} bands.")
    return cube
