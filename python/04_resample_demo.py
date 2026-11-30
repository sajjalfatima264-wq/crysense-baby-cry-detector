"""
STEPS 4-5 (Python side) - Sampling, Nyquist, aliasing and resampling.

Takes one cry clip at its native rate and, for integer decimation factors M:
  - resamples with anti-alias filtering   (scipy.signal.resample_poly)
  - decimates WITHOUT anti-alias filtering (x[::M])
Both end at exactly fs/M, so the spectra are directly comparable. It then quantifies how
much out-of-band energy folds back into the baseband (aliasing). Finally it shows the
resampling actually used by the pipeline (native -> FS_TARGET).

Outputs: results/figures/step5_resampling.png, results/tables/step5_resampling.csv
Do the matching MATLAB version in matlab/step4_sampling_nyquist.m and step5_resampling.m.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

import config as C
import utils as U

FACTORS = (4, 10)          # stress factors that make aliasing visible


def psd_db(x, fs, nper=2048):
    f, p = signal.welch(x, fs, nperseg=nper)
    return f, 10 * np.log10(p + 1e-14), p


def main():
    meta = pd.read_csv(C.META_CSV)
    r = meta[meta.label == 1].iloc[0]
    x, fs = U.load_audio(C.RAW_CRY / r.filename)
    x = U.peak_normalise(x)
    print(f"{r.filename}: native fs = {fs} Hz, {len(x)/fs:.2f} s")

    f0, p0db, p0 = psd_db(x, fs, 4096)
    rows, cases = [], []
    for M in FACTORS:
        fs_new = fs / M
        good = signal.resample_poly(x, 1, M)
        bad = U.naive_decimate(x, M)
        fg, gdb, pg = psd_db(good, fs_new)
        fb, bdb, pb = psd_db(bad, fs_new)
        ny = fs_new / 2
        above = p0[f0 > ny].sum() / p0.sum()          # energy that must be removed first
        band = fg < 0.9 * ny
        excess = (pb[band].sum() - pg[band].sum()) / pg[band].sum()
        rows.append(dict(M=M, new_fs=fs_new, new_nyquist=ny,
                         orig_energy_above_new_nyquist_pct=100 * above,
                         inband_energy_excess_naive_vs_antialiased_pct=100 * excess))
        cases.append((M, fs_new, fg, gdb, fb, bdb))
    pd.DataFrame(rows).to_csv(C.TAB_DIR / "step5_resampling.csv", index=False)
    print(pd.DataFrame(rows).round(2).to_string(index=False))

    # what the pipeline really does
    pipe = U.resample_audio(x, fs, C.FS_TARGET)
    fp, pdb, _ = psd_db(pipe, C.FS_TARGET)
    print(f"\nPipeline: {fs} Hz -> {C.FS_TARGET} Hz via polyphase anti-aliased resampling "
          f"(energy above the new Nyquist in the original: {100*p0[f0 > C.FS_TARGET/2].sum()/p0.sum():.2f} %)")

    fig, ax = plt.subplots(len(cases) + 1, 1, figsize=(10, 3.1 * (len(cases) + 1)))
    ax[0].plot(f0 / 1000, p0db, label=f"original ({fs} Hz)")
    ax[0].plot(fp / 1000, pdb, label=f"pipeline: resampled to {C.FS_TARGET} Hz", alpha=.8)
    ax[0].legend(fontsize=7); ax[0].set_title("Original vs pipeline resampling")
    for a, (M, fs_new, fg, gdb, fb, bdb) in zip(ax[1:], cases):
        a.plot(fg / 1000, gdb, label="anti-aliased (resample_poly)")
        a.plot(fb / 1000, bdb, label="naive x[::M] (aliased)", alpha=.8)
        a.axvline(fs_new / 2000, color="k", ls="--", lw=.8, label="new Nyquist")
        a.set_title(f"Decimation by M = {M} -> fs = {fs_new:.0f} Hz"); a.legend(fontsize=7)
    for a in ax: a.set_xlabel("kHz"); a.set_ylabel("dB")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "step5_resampling.png", dpi=150)
    print("saved results/figures/step5_resampling.png")


if __name__ == "__main__":
    main()
