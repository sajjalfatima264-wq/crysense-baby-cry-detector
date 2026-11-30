"""
STEPS 5-6 (batch) - Resample every clip to FS_TARGET and apply the FIR band-pass.

  data/processed/resampled/  <- resampled only      (baseline variant "resampled")
  data/processed/filtered/   <- resampled + FIR     (variant "filtered")

The pass-band comes from results/tables/filter_suggestion.json (03_explore_audio.py)
unless FILTER_BAND_OVERRIDE is set. Coefficients are saved to results/tables/fir_coeffs_python.csv.
If you export matlab coefficients to results/tables/fir_coeffs_matlab.csv the two designs are compared.
"""
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

import config as C
import utils as U


def main():
    meta = pd.read_csv(C.META_CSV)
    f_lo, f_hi = U.get_filter_band()
    fs = C.FS_TARGET
    b = U.design_bandpass_fir(fs, f_lo, f_hi)
    print(f"FIR band-pass: {f_lo:.0f}-{f_hi:.0f} Hz, {len(b)} taps, {C.FIR_WINDOW}, fs={fs} Hz")
    pd.DataFrame({"b": b}).to_csv(C.TAB_DIR / "fir_coeffs_python.csv", index=False)

    (C.PROCESSED / "resampled").mkdir(parents=True, exist_ok=True)
    (C.PROCESSED / "filtered").mkdir(parents=True, exist_ok=True)
    for r in meta.itertuples():
        x, fs0 = U.load_audio((C.RAW_CRY if r.label else C.RAW_NONCRY) / r.filename)
        y = U.resample_audio(x, fs0, fs)
        sf.write(C.PROCESSED / "resampled" / r.filename, y, fs, subtype="FLOAT")
        sf.write(C.PROCESSED / "filtered" / r.filename, U.apply_fir_zero_delay(y, b), fs, subtype="FLOAT")
    print(f"Processed {len(meta)} clips.")

    # ---- Step 6 figure: magnitude, phase, group delay, impulse response -------
    w, h = signal.freqz(b, 1, worN=4096, fs=fs)
    _, gd = signal.group_delay((b, [1.0]), w=4096, fs=fs)
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    ax[0, 0].plot(w, 20 * np.log10(np.abs(h) + 1e-12)); ax[0, 0].set_ylim(-90, 5)
    for e in (f_lo, f_hi): ax[0, 0].axvline(e, color="r", ls="--", lw=.8)
    ax[0, 0].set(title="Magnitude response", xlabel="Hz", ylabel="dB")
    ax[0, 1].plot(w, np.unwrap(np.angle(h))); ax[0, 1].set(title="Phase (linear)", xlabel="Hz", ylabel="rad")
    ax[1, 0].plot(w, gd); ax[1, 0].set(title=f"Group delay (= {(len(b)-1)/2:.0f} samples)", xlabel="Hz", ylabel="samples")
    ax[1, 1].stem(b, markerfmt=".", basefmt=" "); ax[1, 1].set(title="Impulse response h[n]", xlabel="n")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "step6_fir_response_python.png", dpi=150); plt.close(fig)

    # ---- measured design figures -------------------------------------------------
    mag = 20 * np.log10(np.abs(h) + 1e-12)
    trans = 3.3 * fs / len(b)                       # Hamming transition-width rule of thumb
    # fir1/firwin cut-offs are the -6 dB points, so the usable pass-band starts half a
    # transition width inside them.
    inband = (w >= f_lo + trans / 2) & (w <= f_hi - trans / 2)
    stop = (w <= max(f_lo - trans / 2, 0)) | (w >= f_hi + trans / 2)
    print(f"Passband ripple  : {mag[inband].max()-mag[inband].min():.2f} dB")
    print(f"Stopband max     : {mag[stop].max():.1f} dB  (beyond transition band of ~{trans:.0f} Hz)")

    m = C.TAB_DIR / "fir_coeffs_matlab.csv"
    if m.exists():
        bm = pd.read_csv(m, header=None).values.ravel().astype(float)
        if len(bm) == len(b):
            print(f"Max |python - matlab| coefficient difference: {np.max(np.abs(bm-b)):.2e}")
        else:
            print("MATLAB coefficient file length differs from the Python design.")


if __name__ == "__main__":
    main()
