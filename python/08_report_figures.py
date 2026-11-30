"""
STEP 8 - Report figures.
  step8_original_vs_filtered.png : waveform + spectrum, original (native) vs resampled+filtered
  step8_detection_output.png     : spectrogram + per-segment decisions for a cry clip and a noise clip
  step8_confusion_matrix.png     : confusion matrices of the baseline variants
Uses the thresholds from results/tables/baseline_thresholds.json (variant filtered|v2_+flatness,
change VARIANT below to plot another).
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

VARIANT = "filtered|v2_+flatness"


def path_of(r, folder=None):
    if folder:
        return C.PROCESSED / folder / r.filename
    return (C.RAW_CRY if r.label else C.RAW_NONCRY) / r.filename


def main():
    meta = pd.read_csv(C.META_CSV)
    thr = json.loads((C.TAB_DIR / "baseline_thresholds.json").read_text())[VARIANT]
    audio = VARIANT.split("|")[0]
    test = meta[meta.fold.isin(C.TEST_FOLDS)]
    cry = test[test.label == 1].iloc[0]
    noise = test[test.category == "vacuum_cleaner"].iloc[0]

    # ---- original vs filtered ------------------------------------------------
    fig, ax = plt.subplots(2, 2, figsize=(11, 6))
    for j, r in enumerate((cry, noise)):
        x0, fs0 = U.load_audio(path_of(r)); x1, fs1 = U.load_audio(path_of(r, "filtered"))
        ax[0, j].plot(np.arange(len(x0)) / fs0, U.peak_normalise(x0), lw=.4, label="original", alpha=.7)
        ax[0, j].plot(np.arange(len(x1)) / fs1, U.peak_normalise(x1) * .8, lw=.4, label="filtered")
        ax[0, j].set(title=f"{r.category}: waveform", xlabel="s"); ax[0, j].legend(fontsize=7)
        f0, p0 = signal.welch(U.peak_normalise(x0), fs0, nperseg=2048)
        f1, p1 = signal.welch(U.peak_normalise(x1), fs1, nperseg=2048)
        ax[1, j].semilogy(f0 / 1000, p0, label="original"); ax[1, j].semilogy(f1 / 1000, p1, label="filtered")
        ax[1, j].set(title="spectrum", xlabel="kHz", xlim=(0, 8)); ax[1, j].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "step8_original_vs_filtered.png", dpi=150); plt.close(fig)

    # ---- detection output -------------------------------------------------------
    fig, ax = plt.subplots(2, 1, figsize=(10, 6))
    for a, r in zip(ax, (cry, noise)):
        x, fs = U.load_audio(path_of(r, audio)); x = U.peak_normalise(x)
        f, t, S = signal.spectrogram(x, fs, nperseg=512, noverlap=384)
        a.pcolormesh(t, f / 1000, 10 * np.log10(S + 1e-12), shading="auto", rasterized=True)
        a.set_ylim(0, fs / 2000); a.set(title=f"{r.category} (true label: {'CRY' if r.label else 'no cry'})",
                                        xlabel="s", ylabel="kHz")
        segs = pd.DataFrame(U.segment_features(x, fs)); 
        if len(segs):
            pred = U.rule_predict(segs, thr)
            for s, pr in zip(segs.itertuples(), pred):
                a.axvspan(s.t_start, s.t_start + C.SEG_SECONDS, ymin=.93, ymax=1,
                          color="red" if pr else "green", alpha=.9)
                a.text(s.t_start + .5, fs / 2000 * .9, "CRY" if pr else "no cry", ha="center",
                       color="white", fontsize=8, weight="bold")
    fig.suptitle(f"Step 8 - detector output ({VARIANT}); red = flagged as cry")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "step8_detection_output.png", dpi=150); plt.close(fig)

    # ---- confusion matrices -----------------------------------------------------
    m = pd.read_csv(C.TAB_DIR / "baseline_metrics.csv")
    fig, ax = plt.subplots(1, len(m), figsize=(3.6 * len(m), 3.6))
    for a, r in zip(np.atleast_1d(ax), m.itertuples()):
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
        a.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm): a.text(j, i, v, ha="center", va="center", fontsize=13)
        a.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["no cry", "cry"], yticklabels=["no cry", "cry"],
              xlabel="predicted", ylabel="true"); a.set_title(r.variant, fontsize=8)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "step8_confusion_matrix.png", dpi=150); plt.close(fig)
    print("saved step8_* figures to", C.FIG_DIR)


if __name__ == "__main__":
    main()
