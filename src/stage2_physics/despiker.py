import numpy as np
import scipy.ndimage
from src.core.cube import HyperCube

def remove_spikes(cube: HyperCube, sigma=3.0, window_size=5) -> HyperCube:
    """
    Stage 2d: Spectral Spike Removal (sigma-clip + interpolation)
    Detects sharp anomalies in the spectral dimension using a moving median filter.
    Replaces identified spikes with interpolated median values.
    """
    print(f"[Stage 2d] Executing Spectral Spike Removal on {cube.sensor} data...")
    
    data = np.copy(cube.data)
    lines, samples, bands = data.shape
    
    # Process line by line to conserve memory
    spikes_corrected = 0
    for i in range(lines):
        row_data = data[i, :, :] # Shape: (samples, bands)
        
        # Apply 1D median filter across the spectral dimension (axis=1)
        # Because row_data is 2D, size=(1, window_size) filters only along bands
        smoothed = scipy.ndimage.median_filter(row_data, size=(1, window_size))
        
        # Calculate residual magnitude
        residual = np.abs(row_data - smoothed)
        
        # Calculate standard deviation of residual per pixel
        std_dev = np.nanstd(residual, axis=1, keepdims=True)
        std_dev[std_dev == 0] = 1e-6
        
        # Sigma clip: anything beyond sigma * std_dev is a spike
        spike_mask = residual > (sigma * std_dev)
        
        # Mask out NaN values to prevent false positives
        spike_mask = spike_mask & ~np.isnan(row_data)
        
        spikes_corrected += np.sum(spike_mask)
        
        # Interpolate by substituting the local median back in
        row_data[spike_mask] = smoothed[spike_mask]
        data[i, :, :] = row_data
        
    print(f"         Removed {spikes_corrected} spectral spikes.")
    
    # Return modified cube
    cube.data = data
    cube.metadata['stage2_spikes_removed'] = True
    return cube
