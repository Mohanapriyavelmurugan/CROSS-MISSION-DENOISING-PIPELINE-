import os
import re
import numpy as np
import spectral.io.envi as envi
import spectral
import warnings

# Use relative imports when deployed, assuming src/ in PYTHONPATH
from src.core.cube import HyperCube

def _load_m3_envi(hdr_path: str) -> HyperCube:
    """Loads M3 ENVI .hdr files."""
    img = envi.open(hdr_path)
    
    # Extract data lazily or into memory (into memory for this pipeline)
    print(f"[Stage 0] Loading M3 data into memory from {hdr_path}...")
    data = img.load() 
    
    # Extract metadata properties
    metadata = img.metadata
    
    # Extract wavelengths (convert from string to float)
    # M3 usually specifies wavelengths in internal metadata
    if 'wavelength' in metadata:
        wavelengths = np.array([float(x) for x in metadata['wavelength']])
    else:
        raise ValueError("No 'wavelength' attribute found in M3 HDR.")
        
    bbl = None
    if 'bbl' in metadata:
        bbl = np.array([int(x) for x in metadata['bbl']])
        
    return HyperCube(
        data=np.array(data),
        wavelengths=wavelengths,
        sensor='M3',
        metadata=metadata,
        bbl=bbl
    )

def _load_crism_pds(lbl_path: str) -> HyperCube:
    """
    Loads CRISM .lbl PDS3 file or standard ENVI format.
    Many CRISM TRDRs are converted to ENVI. We attempt spectral loading.
    """
    # If the user has a detached .hdr for the CRISM .img, we prefer that
    hdr_fallback = lbl_path.replace('.lbl', '.hdr').replace('.LBL', '.HDR')
    
    if os.path.exists(hdr_fallback):
        print(f"[Stage 0] Found ENVI header for CRISM at {hdr_fallback}, using ENVI loader.")
        img = envi.open(hdr_fallback)
        data = img.load()
        metadata = img.metadata
        if 'wavelength' in metadata:
            wavelengths = np.array([float(x) for x in metadata['wavelength']])
        else:
            # Fallback for CRISM L/S bands if not in header (typically 544 total)
            warnings.warn("No wavelengths in header! Will need a custom wavelength mapping mapping file for CRISM.")
            wavelengths = np.arange(data.shape[2]) # Dummy fallback temporarily
            
        bbl = np.array([int(x) for x in metadata['bbl']]) if 'bbl' in metadata else None
        
        return HyperCube(
            data=np.array(data),
            wavelengths=wavelengths,
            sensor='CRISM',
            metadata=metadata,
            bbl=bbl
        )
    else:
        print(f"[Stage 0] No ENVI header found. Parsing raw PDS3 label for {lbl_path}")
        
        img_path = lbl_path.replace('.lbl', '.img').replace('.LBL', '.IMG')
        if not os.path.exists(img_path):
            img_path = lbl_path.replace('.lbl', '.IMG').replace('.LBL', '.img')
            
        with open(lbl_path, 'r') as f:
            lbl_text = f.read()
            
        lines = int(re.search(r'LINES\s*=\s*(\d+)', lbl_text).group(1))
        samples = int(re.search(r'LINE_SAMPLES\s*=\s*(\d+)', lbl_text).group(1))
        bands = int(re.search(r'BANDS\s*=\s*(\d+)', lbl_text).group(1))
        
        sample_type = re.search(r'SAMPLE_TYPE\s*=\s*([A-Z_]+)', lbl_text).group(1)
        if sample_type == 'PC_REAL':
            dtype = np.dtype('<f4')
        else:
            dtype = np.dtype('>f4')
            
        storage = re.search(r'BAND_STORAGE_TYPE\s*=\s*([A-Z_]+)', lbl_text).group(1)
        
        raw_data = np.fromfile(img_path, dtype=dtype)
        
        # Calculate elements
        num_elements = lines * bands * samples
        # Ignore trailing metadata / tables in the binary file if any
        data_subset = raw_data[:num_elements]
        
        if storage == 'LINE_INTERLEAVED':
            data = data_subset.reshape((lines, bands, samples))
            data = data.transpose((0, 2, 1))  # (lines, samples, bands)
        elif storage == 'BAND_SEQUENTIAL':
            data = data_subset.reshape((bands, lines, samples))
            data = data.transpose((1, 2, 0))  # (lines, samples, bands)
        else:
            data = data_subset.reshape((lines, samples, bands))

        wavelengths = np.arange(bands, dtype=np.float32) 
        
        return HyperCube(
            data=np.array(data),
            wavelengths=wavelengths,
            sensor='CRISM',
            metadata={'pds_fallback': True},
            bbl=None
        )

def load_scene(path: str) -> HyperCube:
    """
    Primary ingestion point. 
    Determines sensor and format dynamically based on path.
    """
    path_lower = path.lower()
    
    if 'm3' in path_lower and (path_lower.endswith('.hdr') or path_lower.endswith('.img')):
        # M3 is natively ENVI
        if path_lower.endswith('.img'):
            path = path[:-4] + '.hdr' # Spectral needs the hdr path
        return _load_m3_envi(path)
        
    elif 'crism' in path_lower or 'frt' in path_lower:
        return _load_crism_pds(path)
        
    else:
        raise ValueError(f"Unrecognized sensor pattern in path: {path}")

