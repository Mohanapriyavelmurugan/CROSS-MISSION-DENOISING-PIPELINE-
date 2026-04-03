from src.core.cube import HyperCube
from src.stage1_noise.profiler import NoiseReport
from src.stage2_physics.despiker import remove_spikes
from src.stage2_physics.smile_correction import correct_smile
from src.stage2_physics.atm_correction import remove_atm_gases
from src.stage2_physics.thermal_correction import subtract_planck_thermal

def apply_physics_corrections(cube: HyperCube, report: NoiseReport) -> HyperCube:
    """
    Stage 2: Physics-Based Corrections Router
    Selectively executes modular physics corrections based on flags in NoiseReport.
    
    Workflows:
    2a: Spectral Smile (wavelength recalibration)
    2b: Atmospheric CO2 + Dust [CRISM only]
    2c: Thermal Residual (Planck subtraction)
    2d: Spectral Spike Removal (sigma-clip + interpolation)
    """
    print(f"\n[Stage 2] Commencing Physics-Based Corrections for {cube.sensor}...")
    
    # 2a: Spectral Smile
    if getattr(report, 'has_smile', False):
        cube = correct_smile(cube)
        
    # 2b: Atmospheric CO2 + Dust
    if getattr(report, 'has_co2_artifacts', False):
        cube = remove_atm_gases(cube)
        
    # 2c: Thermal Residual
    if getattr(report, 'has_thermal', False):
        cube = subtract_planck_thermal(cube)
        
    # 2d: Spectral Spike Removal
    if getattr(report, 'has_spikes', False):
        cube = remove_spikes(cube, sigma=3.0, window_size=5)
        
    print("[Stage 2] Physics Corrections Completed.")
    return cube
