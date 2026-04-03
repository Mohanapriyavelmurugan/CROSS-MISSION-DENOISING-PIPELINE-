from src.core.cube import HyperCube
from src.stage1_noise.profiler import NoiseReport

def run_physics_quality_check(cube: HyperCube, original_report: NoiseReport):
    """
    INTER-STAGE B: PHYSICS QUALITY CHECK
    Verifies that the Physics-Based Corrections successfully eliminated deterministic noise.
    Smile corrected? / CO2 gone? / Thermal slope flat? / No spikes?
    """
    print(f"\n[Inter-Stage B] Initiating Physics Quality Check for {cube.sensor}...")
    
    passed = True
    
    # Check Spikes
    if getattr(original_report, 'has_spikes', False):
        if not cube.metadata.get('stage2_spikes_removed', False):
            print("  [FAIL] Spikes were flagged but not removed by Stage 2d.")
            passed = False
        else:
            print("  [PASS] Spikes successfully interpolated.")
            
    # As 2a, 2b, 2c modules are built, their validation logic will be added here
    if passed:
        print("[Inter-Stage B] Status: PASSED. Cube is ready for Stage 3 (ML-Denoising).")
    else:
        print("[Inter-Stage B] Status: FAILED. Check Stage 2 output.")
        
    return passed
