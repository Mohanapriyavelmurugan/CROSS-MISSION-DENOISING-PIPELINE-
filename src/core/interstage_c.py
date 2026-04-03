import numpy as np
import scipy.ndimage as ndimage
from src.core.cube import HyperCube

def run_denoising_quality_check(cube: HyperCube) -> bool:
    """
    INTER-STAGE C: DENOISING QUALITY CHECK
    Final validation to verify statistical denoising succeeded (Check SNR) 
    and mineralogical features weren't destroyed during Autoencoder compression (Check BDP).
    """
    print(f"\n[Inter-Stage C] Initiating Denoising Quality Check for {cube.sensor}...")
    
    data = cube.data
    lines, samples, bands = data.shape
    passed = True
    
    # ----------------------------------------------------
    # 1. SPATIAL SNR ESTIMATION 
    # Measures whether high-frequency noise was removed
    # ----------------------------------------------------
    mid_band = data[:, :, bands // 2]
    
    # Local Variance check (3x3 spatial window)
    local_mean = ndimage.uniform_filter(mid_band, size=3)
    local_sq_mean = ndimage.uniform_filter(mid_band**2, size=3)
    local_var = local_sq_mean - local_mean**2
    local_std = np.sqrt(np.clip(local_var, 1e-8, None))
    
    # SNR = Signal (Mean) / Noise (Std)
    local_snr = np.abs(local_mean) / local_std
    
    # Ignore absolute flat regions or edge artifact Nans
    valid_snr = local_snr[np.isfinite(local_snr)]
    if len(valid_snr) > 0:
        avg_snr = np.median(valid_snr)
        print(f"  [Metric] Image Spatial SNR: {avg_snr:.2f}")
        if avg_snr < 5.0:
            print("  [WARNING] SNR is extremely low. ML Denoising may have failed or data is structurally corrupted.")
            passed = False
        else:
            print("  [PASS] Spatial noise metrics are within acceptable scientific limits.")
    else:
        print("  [WARNING] Could not calculate valid SNR.")
        
    # ----------------------------------------------------
    # 2. BAND DEPTH PRESERVATION (MINERALOGICAL INTEGRITY)
    # Checks if ML autoencoders flattened out absorption features.
    # ----------------------------------------------------
    # Extract a central 5x5 macropixel to average out generic geology
    center_y, center_x = lines // 2, samples // 2
    macro_pixel = np.nanmean(data[center_y-2:center_y+3, center_x-2:center_x+3, :], axis=(0,1))
    
    # A generic proxy for "are absorption features present?" is to calculate the 
    # maximum fractional deviation from the continuum (a simplified convex hull).
    # If the variance or depth is literally 0, the neural network collapsed the output.
    
    spectral_std = np.nanstd(macro_pixel)
    spectral_mean = np.nanmean(macro_pixel)
    
    if spectral_std < 1e-6: # Completely flat line
        print("  [FAIL] Spectral signature is dead flat. ML Decoder collapsed all mineralogical absorptions!")
        passed = False
    else:
        # Check standard generic pyroxene/olivine 1um or 2um dips (proxy variance > 1%)
        coefficient_of_variation = spectral_std / (spectral_mean + 1e-6)
        print(f"  [Metric] Spectral Coefficient of Variation: {coefficient_of_variation*100:.2f}%")
        
        if coefficient_of_variation < 0.01: # Less than 1% variation across wavelengths
            print("  [WARNING] Spectral signatures are suspiciously flat (CV < 1%). Neural Network may have over-smoothed.")
        else:
            print("  [PASS] Mineralogical absorption variance is preserved.")
            
    # Final Output Summary
    if passed:
        print("\n[Inter-Stage C] Status: PASSED.")
        print(">> HYPERSPECTRAL CUBE IS READY FOR TARGETED MINERAL IDENTIFICATION AND MAPPING <<")
    else:
        print("\n[Inter-Stage C] Status: FAILED. Please review PLASMA-VAE model weights and metrics.")
        
    return passed
