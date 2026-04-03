import numpy as np
from dataclasses import dataclass
from typing import Optional

@dataclass
class HyperCube:
    """
    Standardized hyperspectral data representation.
    Designed to work identically whether M3 or CRISM data is ingested.
    """
    data: np.ndarray       # Hyperspectral cube of shape [Height, Width, Bands]
    wavelengths: np.ndarray  # Array of shape [Bands] with wavelength values in nanometers
    sensor: str            # 'M3' or 'CRISM'
    metadata: dict         # Store any raw metadata keys (like solar elevation, path, etc.)
    bbl: Optional[np.ndarray] = None # Bad Band List, shape [Bands] where 0=bad, 1=good

    def __post_init__(self):
        """Sanity Checks after initialization."""
        assert len(self.data.shape) == 3, f"Data must be 3D [H, W, B], got {self.data.shape}"
        assert self.data.shape[2] == len(self.wavelengths), (
            f"Band count mismatch: data {self.data.shape[2]} vs wavelengths {len(self.wavelengths)}"
        )
        
        # Replace extreme NaN/pds no-data values with np.nan
        # Specifically targeting CRISM/M3 no-data fillers like 65535 or -999.0
        self.data[(self.data < -100) | (self.data > 65000)] = np.nan
        
        # Print Sanity check stats
        print(f"[Sanity Check] Loaded {self.sensor} Cube")
        print(f"Shape: {self.data.shape[0]}x{self.data.shape[1]} spatial, {self.data.shape[2]} bands")
        print(f"Wavelength Range: {np.nanmin(self.wavelengths):.2f} nm to {np.nanmax(self.wavelengths):.2f} nm")
        valid_pixels = np.isfinite(self.data).sum() / self.data.size * 100
        print(f"Valid Data (Non-NaN): {valid_pixels:.2f}%")

    def apply_bbl(self):
        """Filters out bands flagged as bad in the BBL"""
        if self.bbl is not None:
            good_bands = self.bbl > 0
            self.data = self.data[:, :, good_bands]
            self.wavelengths = self.wavelengths[good_bands]
            self.bbl = self.bbl[good_bands]
            print(f"[Stage 0] Applied BBL. Kept {good_bands.sum()} / {len(good_bands)} bands.")
