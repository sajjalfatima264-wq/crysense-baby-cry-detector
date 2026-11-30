"""Run the whole Python pipeline in order. Usage: python run_all.py [--per-class 8]"""
import subprocess, sys
from pathlib import Path

here = Path(__file__).parent
extra = sys.argv[1:]
steps = [("01_download_data.py", extra), ("02_build_dataset.py", extra), ("03_explore_audio.py", []),
         ("04_resample_demo.py", []), ("05_filter_dataset.py", []), ("06_baseline_detector.py", []),
         ("07_ml_comparison.py", []), ("08_report_figures.py", [])]
for s, a in steps:
    print(f"\n===== {s} =====", flush=True)
    r = subprocess.run([sys.executable, str(here / s), *a])
    if r.returncode:
        sys.exit(f"{s} failed")
print("\nAll done. Figures: results/figures, tables: results/tables")
