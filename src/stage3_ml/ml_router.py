from src.core.cube import HyperCube
from src.stage1_noise.profiler import NoiseReport
from src.stage3_ml.cnn_destriper import remove_stripes_dncnn
from src.stage3_ml.plasma_vae import execute_plasma_vae

def execute_ml_denoising(cube: HyperCube, report: NoiseReport) -> HyperCube:
    """
    STAGE 3: ML-BASED DENOISING
    Conditionally routes the cube through Machine Learning models based on remaining noise.
    """
    print(f"\n[Stage 3] Commencing ML-Based Denoising for {cube.sensor}...")
    
    # 3a: CNN Destriper (DnCNN) - Handle deterministic spatial stripes using Deep Learning
    if getattr(report, 'has_stripes', False):
        cube = remove_stripes_dncnn(cube, weights_path=None) # Weights passed later
    else:
        print("[Stage 3a] CNN Destriper skipped. No stripes detected in dataset.")
        
    # 3b: PLASMA-VAE (Phase 1) - Handle statistical noises
    needs_plasma = getattr(report, 'has_gaussian', False) or getattr(report, 'has_shot_noise', False)
    if needs_plasma:
        cube = execute_plasma_vae(cube, weights_path=None) 
    else:
        print("[Stage 3b] PLASMA-VAE skipped. No Gaussian or Shot noise detected.")
        
    print("[Stage 3] ML Denoising Router Finished.")
    return cube
