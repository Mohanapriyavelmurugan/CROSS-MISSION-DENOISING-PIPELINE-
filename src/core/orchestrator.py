import os
import re
import numpy as np
from src.stage0_io.loader import load_scene
from src.stage1_noise.profiler import characterize_noise
from src.stage2_physics.corrector import apply_physics_corrections
from src.core.interstage_b import run_physics_quality_check
from src.stage3_ml.ml_router import execute_ml_denoising
from src.core.interstage_c import run_denoising_quality_check

def run_decision_gate(cube_path: str):
    """
    Executes Stage 0 (Load), Stage 1 (Profile Noise), and Inter-Stage A (Decision Gate).
    """
    print(f"\n{'='*60}")
    print(f"PIPELINE STARTING: {os.path.basename(cube_path)}")
    print(f"{'='*60}")
    
    # STAGE 0: Load Data
    try:
        cube = load_scene(cube_path)
    except Exception as e:
        print(f"[ERROR Stage 0] Failed to load {cube_path}: {e}")
        return None, None
        
    # STAGE 1: Noise Characterization
    try:
        report = characterize_noise(cube)
    except Exception as e:
        print(f"[ERROR Stage 1] Profiling failed: {e}")
        return cube, None
        
    # INTER-STAGE A: Decision Gate & Markdown output
    markdown_output = report.generate_markdown()
    
    # Dynamically locate the targeted "Scene X" base folder
    scene_match = re.search(r'(?i)(.*?Scene \d+)', cube_path)
    if scene_match:
        base_dir = scene_match.group(1)
    else:
        # Fallback to the same exact directory if no "Scene X" hierarchy is found
        base_dir = os.path.dirname(cube_path)
        
    log_dir = os.path.join(base_dir, "Outputs")
    os.makedirs(log_dir, exist_ok=True)
    report_filename = os.path.join(log_dir, f"{os.path.basename(cube_path)}_noise_report.md")
    
    with open(report_filename, "w") as f:
        f.write(markdown_output)
        
    print("\n[Inter-Stage A] Decision Gate Output:")
    print(markdown_output)
    print(f"Decision Gate report saved to {report_filename}")
    
    # STAGE 2: Physics-Based Corrections
    cube = apply_physics_corrections(cube, report)
    
    # INTER-STAGE B: Physics Quality Check
    passed = run_physics_quality_check(cube, report)
    
    if not passed:
        print("[System] Terminating pipeline due to Inter-Stage B failure.")
        return cube, report
        
    # STAGE 3: ML-Based Denoising
    cube = execute_ml_denoising(cube, report)
    
    # INTER-STAGE C: Denoising Quality Check
    final_pass = run_denoising_quality_check(cube)
    if not final_pass:
        print("[System] Review required before mineral identification algorithms.")
        
    # Final Export
    output_cube_path = os.path.join(log_dir, f"{os.path.basename(cube_path)}_DENOISED.npy")
    np.save(output_cube_path, cube.data)
    print(f"\n[System] Denoised scene successfully saved to disk: \n{output_cube_path}")
    
    return cube, report

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Hyperspectral Pipeline Master Orchestrator")
    parser.add_argument("--m3", type=str, help="Path to a specific M3 .HDR file.", default=None)
    parser.add_argument("--crism", type=str, help="Path to a specific CRISM .LBL file.", default=None)
    
    args = parser.parse_args()
    
    # Process custom arguments if provided
    if args.m3 or args.crism:
        if args.m3:
            if os.path.exists(args.m3):
                run_decision_gate(args.m3)
            else:
                print(f"[Error] The provided M3 path {args.m3} does not exist.")
                
        if args.crism:
            if os.path.exists(args.crism):
                run_decision_gate(args.crism)
            else:
                print(f"[Error] The provided CRISM path {args.crism} does not exist.")
    else:
        # Default testing paths
        m3_path = r"D:\NEW CROSS MISSION\Data\Scene 1\M3\M3G20081118T222604_V01_RFL.HDR"
        crism_path = r"D:\NEW CROSS MISSION\Data\Scene 1\CRISM\frt000027e2_01_if156l_trr3.lbl"
        
        # We are setting up the orchestrator logic cleanly.
        if os.path.exists(m3_path):
            m3_result = run_decision_gate(m3_path)
            if m3_result[0] is not None:
                m3_cube, m3_report = m3_result
        else:
            print(f"Warning: Local path {m3_path} not found on this system.")
            
        if os.path.exists(crism_path):
            crism_result = run_decision_gate(crism_path)
            if crism_result[0] is not None:
                crism_cube, crism_report = crism_result
        else:
            print(f"Warning: Local path {crism_path} not found on this system.")
