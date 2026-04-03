import numpy as np
import scipy.ndimage as ndimage
from dataclasses import dataclass
from src.core.cube import HyperCube

@dataclass
class NoiseReport:
    """Holds boolean flags and intensity metrics for all 7 noise types."""
    has_smile: bool
    has_stripes: bool
    has_spikes: bool
    has_gaussian: bool
    has_shot_noise: bool
    has_thermal: bool
    has_co2_artifacts: bool
    
    # Intensities / Metrics
    stripe_intensity: float
    spike_count: int
    gaussian_variance: float
    shot_correlation: float
    
    def generate_markdown(self) -> str:
        return (
            "## Stage 1: Noise Characterization Report\n"
            f"- **Smile**: {'Yes' if self.has_smile else 'No'}\n"
            f"- **Stripes**: {'Yes' if self.has_stripes else 'No'} (Intensity: {self.stripe_intensity:.4f})\n"
            f"- **Spikes**: {'Yes' if self.has_spikes else 'No'} (Count: {self.spike_count})\n"
            f"- **Gaussian Noise**: {'Yes' if self.has_gaussian else 'No'} (Variance: {self.gaussian_variance:.4f})\n"
            f"- **Shot Noise**: {'Yes' if self.has_shot_noise else 'No'} (Corr: {self.shot_correlation:.4f})\n"
            f"- **Thermal**: {'Yes' if self.has_thermal else 'No'}\n"
            f"- **CO2 Artifacts**: {'Yes' if self.has_co2_artifacts else 'No'}\n"
        )

def characterize_noise(cube: HyperCube) -> NoiseReport:
    """
    Analyzes the HyperCube for the 7 specific noise patterns automatically.
    """
    print(f"\n[Stage 1] Characterizing Noise for {cube.sensor} scene...")
    data = cube.data
    waves = cube.wavelengths
    H, W, B = data.shape
    
    # 1. Stripes (Vertical Pushbroom Noise)
    # Check variance of column means vs row means in a representative band (e.g. middle band)
    mid_b = B // 2
    img_slice = data[:, :, mid_b]
    valid_slice = np.nan_to_num(img_slice, nan=np.nanmean(img_slice))
    col_means = np.mean(valid_slice, axis=0)
    col_mean_variance = np.var(col_means)
    stripe_intensity = float(col_mean_variance)
    has_stripes = stripe_intensity > 0.0001  # Arbitrary threshold to be tuned
    
    # 2. Spikes (Salt & Pepper / Dead Pixels)
    # Use a median filter to find extreme outliers
    median_filtered = ndimage.median_filter(valid_slice, size=3)
    diff = np.abs(valid_slice - median_filtered)
    sigma = np.std(diff)
    spikes = diff > (5 * sigma + 1e-6)
    spike_count = int(np.sum(spikes))
    has_spikes = spike_count > 0

    # 3. Gaussian Noise (High Frequency Variance)
    # Estimate variance over flat/homogeneous spatial regions using Laplacian
    laplacian = ndimage.laplace(valid_slice)
    gaussian_variance = float(np.var(laplacian))
    has_gaussian = gaussian_variance > 1e-5

    # 4. Shot Noise (Poisson)
    # Shot noise variance scales with signal mean. Check correlation across bands.
    band_means = np.nanmean(data, axis=(0,1))
    band_vars = np.nanvar(data, axis=(0,1))
    valid_mask = np.isfinite(band_means) & np.isfinite(band_vars)
    if valid_mask.sum() > 2:
        shot_correlation = float(np.corrcoef(band_means[valid_mask], band_vars[valid_mask])[0, 1])
    else:
        shot_correlation = 0.0
    has_shot_noise = shot_correlation > 0.7  # High correlation -> Poisson-dominated

    # 5. Spectral Smile (Cross track wavelength shift)
    # We estimate this by checking if the band showing minimum reflectance (absorption dip)
    # shifts position spatially.
    # Simplified Check: Do cross-track edge pixels differ significantly in dip wavelength from center pixels?
    edge_idx, center_idx = 0, W // 2
    # Find global absorption dip 
    mean_spectra = np.nanmean(data, axis=(0,1))
    main_dip_idx = np.argmin(mean_spectra)
    # Search window around the dip
    window = slice(max(0, main_dip_idx-5), min(B, main_dip_idx+6))
    
    edge_spectra = np.nanmean(data[:, edge_idx, window], axis=0)
    center_spectra = np.nanmean(data[:, center_idx, window], axis=0)
    
    if np.any(np.isnan(edge_spectra)) or np.any(np.isnan(center_spectra)):
        has_smile = False 
    else:
        has_smile = np.argmin(edge_spectra) != np.argmin(center_spectra)

    # 6. Thermal
    # For M3, thermal emission dominates > 2.5um causing a sharp positive slope.
    # We check if the tail (last 10% bands) has a strong positive derivative.
    has_thermal = False
    if cube.sensor == 'M3':
        tail_idx = int(0.9 * B)
        avg_tail = np.nanmean(data[:, :, tail_idx:], axis=(0,1))
        # If the last bands are increasing significantly
        if len(avg_tail) > 1:
            slope = np.polyfit(np.arange(len(avg_tail)), avg_tail, 1)[0]
            if slope > 0.001:  
                has_thermal = True

    # 7. CO2 Artifacts
    # For CRISM, a massive triplet atmospheric absorption is at ~2.0 um.
    has_co2_artifacts = False
    if cube.sensor == 'CRISM':
        # Locate wavelengths near 2.0 um
        dist_to_2um = np.abs(waves - 2.0) if np.nanmax(waves) < 100 else np.abs(waves - 2000.0) 
        idx_2um = np.argmin(dist_to_2um)
        if 0 < idx_2um < B-1:
            # Check for a steep V-shape drop at this index
            local_dip = band_means[idx_2um]
            shoulders = (band_means[max(0, idx_2um-10)] + band_means[min(B-1, idx_2um+10)]) / 2
            if local_dip < (0.7 * shoulders): # Deep 30% absorption
                has_co2_artifacts = True

    report = NoiseReport(
        has_smile=has_smile,
        has_stripes=has_stripes,
        has_spikes=has_spikes,
        has_gaussian=has_gaussian,
        has_shot_noise=has_shot_noise,
        has_thermal=has_thermal,
        has_co2_artifacts=has_co2_artifacts,
        stripe_intensity=stripe_intensity,
        spike_count=spike_count,
        gaussian_variance=gaussian_variance,
        shot_correlation=shot_correlation
    )
    
    print("Noise Profile Completed.")
    return report
