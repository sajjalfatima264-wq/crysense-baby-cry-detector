"""
STEP 1 - Acquire and analyse.
Outputs
  results/tables/dataset_summary.csv          per-category counts, durations, sample rates
  results/figures/step1_waveforms.png         one cry + several non-cry waveforms
  results/figures/step1_spectrograms.png      matching spectrograms
  results/figures/step1_avg_spectrum.png      average PSD: cry vs each non-cry category
  results/tables/band_analysis.csv            frequency below which 50/90/95/99 % of cry energy lies
  results/tables/filter_suggestion.json       DATA-DRIVEN pass-band + sampling-rate check

LISTEN to the files too - plots alone are not enough.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

import config as C
import utils as U


def path_of(r):
    return (C.RAW_CRY if r.label else C.RAW_NONCRY) / r.filename


def mean_psd(files, fs_out=None, nper=1024):
    ps = []
    for p in files:
        x, fs = U.load_audio(p)
        if fs_out:
            x = U.resample_audio(x, fs, fs_out); fs = fs_out
        x = U.peak_normalise(x)
        f, pxx = signal.welch(x, fs, nperseg=nper)
        ps.append(pxx)
    return f, np.mean(ps, axis=0)


def main():
    meta = pd.read_csv(C.META_CSV)

    # ---- dataset summary ----------------------------------------------------
    summ = (meta.groupby(["class", "category", "source"])
                .agg(n=("filename", "count"), mean_dur_s=("duration_s", "mean"),
                     sample_rates=("sample_rate", lambda s: sorted(set(s))),
                     channels=("channels", lambda s: sorted(set(s)))).reset_index())
    summ.to_csv(C.TAB_DIR / "dataset_summary.csv", index=False)
    print(summ.to_string(index=False))

    cry = meta[meta.label == 1].reset_index(drop=True)
    non = meta[meta.label == 0].reset_index(drop=True)

    # ---- waveforms & spectrograms (1 cry + 5 contrasting non-cry) -----------
    show = [cry.iloc[0]] + [non[non.category == c].iloc[0] for c in
                            ["vacuum_cleaner", "washing_machine", "keyboard_typing", "cat", "laughing"]]
    fig, ax = plt.subplots(len(show), 1, figsize=(10, 1.6 * len(show)), sharex=True)
    fig2, ax2 = plt.subplots(len(show), 1, figsize=(10, 1.9 * len(show)), sharex=True)
    for i, r in enumerate(show):
        x, fs = U.load_audio(path_of(r)); t = np.arange(len(x)) / fs
        ax[i].plot(t, x, lw=0.4); ax[i].set_ylabel(r.category, rotation=0, ha="right", fontsize=8)
        f, tt, S = signal.spectrogram(x, fs, nperseg=1024, noverlap=768)
        ax2[i].pcolormesh(tt, f / 1000, 10 * np.log10(S + 1e-12), shading="auto", rasterized=True)
        ax2[i].set_ylim(0, 10); ax2[i].set_ylabel(f"{r.category}\nkHz", fontsize=8)
    ax[-1].set_xlabel("time (s)"); ax2[-1].set_xlabel("time (s)")
    fig.suptitle("Step 1 - raw waveforms"); fig2.suptitle("Step 1 - spectrograms (dB)")
    fig.tight_layout(); fig2.tight_layout()
    fig.savefig(C.FIG_DIR / "step1_waveforms.png", dpi=150)
    fig2.savefig(C.FIG_DIR / "step1_spectrograms.png", dpi=150)
    plt.close("all")

    # ---- band analysis on cry class at NATIVE sampling rate (ESC-50 only) ----
    esc_cry = cry[cry.source == "ESC-50"]
    f, p_cry = mean_psd([path_of(r) for r in esc_cry.itertuples()])
    cum = np.cumsum(p_cry) / p_cry.sum()
    q = {k: float(f[np.searchsorted(cum, k / 100)]) for k in (5, 25, 50, 75, 90, 95, 99)}
    pd.DataFrame([q]).rename(columns=lambda k: f"f_at_{k}pct_energy_Hz").to_csv(
        C.TAB_DIR / "band_analysis.csv", index=False)
    print("\nCry energy percentiles (Hz):", {k: round(v) for k, v in q.items()})

    # ---- average PSD: cry vs non-cry categories -----------------------------
    plt.figure(figsize=(10, 4.5))
    plt.semilogy(f / 1000, p_cry, "k", lw=2.2, label="baby_cry (mean)")
    for c in non.category.unique():
        ff, pp = mean_psd([path_of(r) for r in non[non.category == c].itertuples()])
        plt.semilogy(ff / 1000, pp, lw=0.9, label=c)
    plt.xlim(0, 10); plt.ylim(1e-10, 1e-3); plt.xlabel("frequency (kHz)"); plt.ylabel("power spectral density")
    plt.title("Step 1 - average spectrum per class (clips peak-normalised)")
    plt.legend(fontsize=6, ncol=3); plt.tight_layout()
    plt.savefig(C.FIG_DIR / "step1_avg_spectrum.png", dpi=150); plt.close()

    # ---- data-driven choices (to be CHECKED by you against the plots) --------
    f99 = q[99]
    fs_needed = 2 * f99
    nyq = C.FS_TARGET / 2
    f_low = max(100.0, round(q[5] / 50) * 50)                 # central 90 % of cry energy
    f_high = min(0.9 * nyq, max(f_low + 500, round(q[95] / 50) * 50))
    sug = dict(f_low=float(f_low), f_high=float(f_high), fs_target=C.FS_TARGET,
               cry_f99_hz=f99, min_fs_for_99pct_hz=fs_needed,
               fs_target_ok=bool(C.FS_TARGET >= fs_needed),
               note="Suggestion = central 90% of mean cry energy. Verify with the spectra, "
                    "then optionally override in config.FILTER_BAND_OVERRIDE.")
    (C.TAB_DIR / "filter_suggestion.json").write_text(json.dumps(sug, indent=2))
    print(json.dumps(sug, indent=2))
    if not sug["fs_target_ok"]:
        print("[!] FS_TARGET is below 2 x f99: fine only if you deliberately use 8 kHz for a Donate-a-Cry check; otherwise raise it in config.py")


if __name__ == "__main__":
    main()
