"""
DEMO - run the trained baby-cry rule on any WAV file.

Usage (from the python/ folder, venv active):
    python 09_demo_detect.py path/to/clip.wav
    python 09_demo_detect.py path/to/clip.wav --variant "filtered|v2_+flatness"

What it does (the same pipeline as 05 + 06, applied to one new file):
    load -> mono -> resample to FS_TARGET (anti-aliased) -> FIR band-pass (zero delay)
    -> peak-normalise -> 1-s segments -> RMS / centroid / ZCR / flatness
    -> rule with the thresholds tuned on the DEV folds (results/tables/baseline_thresholds.json)
    -> prints "Baby crying" / "No baby crying" per segment and an overall verdict.

Run 06_baseline_detector.py first so the thresholds file exists.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import utils as U


def main():
    ap = argparse.ArgumentParser(description="Baby cry detector demo")
    ap.add_argument("wav", help="WAV file to analyse")
    ap.add_argument("--variant", default="filtered|v2_+flatness",
                    help="which tuned rule to use (key in baseline_thresholds.json)")
    args = ap.parse_args()

    thr_path = C.TAB_DIR / "baseline_thresholds.json"
    if not thr_path.exists():
        sys.exit("No thresholds yet - run 06_baseline_detector.py first.")
    thresholds = json.loads(thr_path.read_text())
    if args.variant not in thresholds:
        sys.exit(f"Unknown variant '{args.variant}'. Choose from: {list(thresholds)}")
    p = thresholds[args.variant]
    use_filter = args.variant.startswith("filtered")

    x, fs = U.load_audio(args.wav)
    x = U.resample_audio(x, fs, C.FS_TARGET)
    if use_filter:
        f_lo, f_hi = U.get_filter_band()
        x = U.apply_fir_zero_delay(x, U.design_bandpass_fir(C.FS_TARGET, f_lo, f_hi))
    x = U.peak_normalise(x)

    seg = pd.DataFrame(U.segment_features(x, C.FS_TARGET))
    if seg.empty:
        sys.exit("Clip is shorter than one segment or completely silent.")
    seg["pred"] = U.rule_predict(seg, p)

    print(f"\nFile: {Path(args.wav).name}   ({len(x) / C.FS_TARGET:.1f} s, rule: {args.variant})")
    if use_filter:
        print(f"FIR band-pass: {f_lo:.0f}-{f_hi:.0f} Hz, {C.FIR_NUMTAPS} taps, {C.FIR_WINDOW} window")
    print(f"{'time (s)':>10}  {'centroid Hz':>11}  {'ZCR':>6}  {'flatness':>8}  decision")
    for r in seg.itertuples():
        verdict = "Baby crying" if r.pred else "No baby crying"
        cen = f"{r.cen_mean:11.0f}" if not np.isnan(r.cen_mean) else f"{'-':>11}"
        zcr = f"{r.zcr_mean:6.3f}" if not np.isnan(r.zcr_mean) else f"{'-':>6}"
        fl = f"{r.flat_mean:8.3f}" if not np.isnan(r.flat_mean) else f"{'-':>8}"
        print(f"{r.t_start:4.0f}-{r.t_start + C.SEG_SECONDS:<4.0f}  {cen}  {zcr}  {fl}  {verdict}")

    n = int(seg.pred.sum())
    overall = "BABY CRYING DETECTED" if n else "No baby crying detected"
    print(f"\nOverall: {overall}  ({n} of {len(seg)} segments flagged)")


if __name__ == "__main__":
    main()
