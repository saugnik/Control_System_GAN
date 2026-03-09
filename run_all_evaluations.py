import os
import subprocess
import sys

def run_script(script_path):
    print(f"\n{'='*50}")
    print(f"Running: {script_path}")
    print(f"{'='*50}")
    
    process = subprocess.Popen([sys.executable, script_path], 
                               stdout=subprocess.PIPE, 
                               stderr=subprocess.STDOUT,
                               universal_newlines=True)
                               
    for line in process.stdout:
        print(line, end='')
        
    process.wait()
    
    if process.returncode != 0:
        print(f"\n[ERROR] Script {script_path} failed with exit code {process.returncode}")
        return False
    
    print(f"\n[SUCCESS] Script {script_path} completed.")
    return True

if __name__ == "__main__":
    # Get the project root directory
    project_root = os.path.dirname(os.path.abspath(__file__))
    
    # List of evaluation scripts to run in logical order
    scripts_to_run = [
        "evaluation/detect_faults.py",
        "evaluation/evaluate_metrics.py",
        "evaluation/roc_curve.py",
        "evaluation/visualize_generated.py",
        "evaluation/correct_trajectory.py"
    ]
    
    print(f"Starting fully automated evaluation pipeline...\n")
    
    success_count = 0
    for script in scripts_to_run:
        full_path = os.path.join(project_root, script)
        if not os.path.exists(full_path):
            print(f"[WARNING] Could not find script at {full_path}")
            continue
            
        if run_script(full_path):
            success_count += 1
            
    print(f"\n{'='*50}")
    print(f"PIPELINE COMPLETE")
    print(f"Successfully ran {success_count}/{len(scripts_to_run)} scripts.")
    print(f"{'='*50}")
