"""Shared helpers: audio I/O, resampling, FIR filtering, framing, features, metrics."""
import json
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal

import config as C

ESC50_RAW = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master"


# ----------------------------------------------------------------- audio I/O
def load_audio(path):
    """Return (mono float32 signal, sample rate). Stereo -> mean of channels."""
    x, fs = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
    return x, int(fs)


def audio_info(path):
    i = sf.info(str(path))
    return dict(sample_rate=i.samplerate, channels=i.channels,
                duration_s=round(i.duration, 3), subtype=i.subtype)


def peak_normalise(x, peak=1.0):
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    return x if m == 0 else (x * (peak / m)).astype(np.float32)


# ------------------------------------------------------- resampling & filter
def resample_audio(x, fs, fs_new):
    """Polyphase resampling. scipy's resample_poly applies an anti-aliasing
    low-pass FIR *before* decimation, so downsampling is alias-protected."""
    if int(fs) == int(fs_new):
        return x.astype(np.float32)
    g = gcd(int(fs), int(fs_new))
    return signal.resample_poly(x, int(fs_new) // g, int(fs) // g).astype(np.float32)


def naive_decimate(x, factor):
    """Keep every `factor`-th sample WITHOUT anti-alias filtering (for the aliasing demo)."""
    return x[::factor].copy()


def design_bandpass_fir(fs, f_lo, f_hi, numtaps=None, window=None):
    numtaps = numtaps or C.FIR_NUMTAPS
    window = window or C.FIR_WINDOW
    return signal.firwin(numtaps, [f_lo, f_hi], pass_zero=False, fs=fs, window=window)


def apply_fir_zero_delay(x, b):
    """Causal FIR filtering with the constant group delay (N-1)/2 removed,
    valid for symmetric (linear-phase) coefficient sets."""
    d = (len(b) - 1) // 2
    y = signal.lfilter(b, [1.0], np.concatenate([x, np.zeros(d, dtype=x.dtype)]))
    return y[d:].astype(np.float32)


def get_filter_band():
    """Pass-band in Hz: manual override > data-driven suggestion file > fallback."""
    if C.FILTER_BAND_OVERRIDE is not None:
        return tuple(C.FILTER_BAND_OVERRIDE)
    p = C.TAB_DIR / "filter_suggestion.json"
    if p.exists():
        d = json.loads(p.read_text())
        return float(d["f_low"]), float(d["f_high"])
    print("[warn] no filter_suggestion.json yet - using FALLBACK_BAND. "
          "Run 03_explore_audio.py first.")
    return C.FALLBACK_BAND


# --------------------------------------------------------- framing/features
def frame_signal(x, frame_len, hop):
    if len(x) < frame_len:
        x = np.pad(x, (0, frame_len - len(x)))
    n = 1 + (len(x) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def frame_features(x, fs, frame_ms=None, hop_ms=None):
    """Short-time RMS energy, spectral centroid (Hz), zero-crossing rate and
    spectral flatness (0 = tonal/peaky, 1 = noise-like)."""
    frame_ms = frame_ms or C.FRAME_MS
    hop_ms = hop_ms or C.HOP_MS
    fl, hop = int(fs * frame_ms / 1000), int(fs * hop_ms / 1000)
    fr = frame_signal(x, fl, hop)
    rms = np.sqrt(np.mean(fr ** 2, axis=1))
    pos = fr >= 0
    zcr = np.mean(pos[:, 1:] != pos[:, :-1], axis=1)
    spec = np.abs(np.fft.rfft(fr * np.hanning(fl), axis=1))
    f = np.fft.rfftfreq(fl, 1.0 / fs)
    cen = (spec * f).sum(axis=1) / (spec.sum(axis=1) + 1e-12)
    # Spectral flatness = geometric mean / arithmetic mean of the power spectrum.
    # FIX (session 8): measure it ONLY inside the analysis pass band. Outside the band
    # the FIR filter (and the resampler's anti-alias filter near Nyquist) leaves almost
    # zero power; those near-zero bins pull the geometric mean - and so the flatness -
    # to ~0 for EVERY signal, so filtered white noise looked as "tonal" as a sine wave
    # (0.001 vs 0.56 unfiltered). Using the same band for both audio variants keeps
    # the feature comparable between "resampled" and "filtered".
    f_lo, f_hi = get_filter_band()
    band = (f >= f_lo) & (f <= f_hi)
    pw = spec[:, band] ** 2 + 1e-12
    flat = np.exp(np.mean(np.log(pw), axis=1)) / pw.mean(axis=1)
    return rms, cen, zcr, flat


def segment_features(x, fs, seg_s=None):
    """Split a (clip-normalised) signal into non-overlapping segments and
    summarise frame features per segment. Returns list of dicts."""
    seg_s = seg_s or C.SEG_SECONDS
    seg_len = int(seg_s * fs)
    rows = []
    for k in range(len(x) // seg_len):
        seg = x[k * seg_len:(k + 1) * seg_len]
        peak = float(np.max(np.abs(seg)))
        if peak < C.SILENCE_PEAK:      # digital-silence padding -> skip
            continue
        rms, cen, zcr, flat = frame_features(seg, fs)
        act = rms > C.ACTIVE_RMS
        n_act = int(act.sum())
        rows.append(dict(
            seg_idx=k, t_start=k * seg_s, peak=peak,
            active_ratio=float(act.mean()),
            rms_mean=float(rms.mean()), rms_max=float(rms.max()),
            cen_mean=float(cen[act].mean()) if n_act else np.nan,
            cen_std=float(cen[act].std()) if n_act else np.nan,
            zcr_mean=float(zcr[act].mean()) if n_act else np.nan,
            zcr_std=float(zcr[act].std()) if n_act else np.nan,
            flat_mean=float(flat[act].mean()) if n_act else np.nan,
            rms_cv=float(rms.std() / (rms.mean() + 1e-12)),
        ))
    return rows


FEATURE_COLS = ["active_ratio", "rms_mean", "rms_max", "cen_mean", "cen_std",
                "zcr_mean", "zcr_std", "flat_mean", "rms_cv"]


def build_segment_table(meta, folder, tag):
    """Feature table for every segment of every clip in `meta` read from
    PROCESSED/<folder>. Clip is peak-normalised first (documented in report)."""
    rows = []
    for r in meta.itertuples():
        x, fs = load_audio(C.PROCESSED / folder / r.filename)
        x = peak_normalise(x)
        for d in segment_features(x, fs):
            d.update(filename=r.filename, label=int(r.label), category=r.category,
                     source=r.source, fold=int(r.fold), variant=tag)
            rows.append(d)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ metrics
def binary_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    div = lambda a, b: a / b if b else 0.0
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    return dict(tp=tp, fp=fp, tn=tn, fn=fn,
                accuracy=div(tp + tn, len(y_true)), precision=prec, recall=rec,
                f1=div(2 * prec * rec, prec + rec), fpr=div(fp, fp + tn))


# ------------------------------------------------------------ rule detector
def rule_predict(df, p):
    """Transparent rule: enough active frames AND centroid in range AND ZCR in range
    (v1, the plan's three features). If p has 'F_HI', spectral flatness must also be
    below it (v2: separates tonal cries from noise-like machines)."""
    ok = ((df.active_ratio >= p["A"])
          & df.cen_mean.between(p["C_LO"], p["C_HI"])
          & df.zcr_mean.between(p["Z_LO"], p["Z_HI"]))
    if "F_HI" in p:
        ok &= df.flat_mean <= p["F_HI"]
    return ok.astype(int).values


# ---------------------------------------------------- ESC-50 file selection
def load_esc50_meta(path=None):
    path = path or (C.DOWNLOADS / "esc50" / "meta" / "esc50.csv")
    return pd.read_csv(path)


def select_esc50(meta, per_class=C.PER_CLASS_DEFAULT, seed=C.RANDOM_SEED):
    """Deterministic selection: all cry clips + `per_class` clips per non-cry class."""
    rng = np.random.RandomState(seed)
    parts = [meta[meta.category == C.CRY_CATEGORY]]
    for cat in C.NONCRY_CATEGORIES:
        sub = meta[meta.category == cat]
        take = min(per_class, len(sub))
        parts.append(sub.iloc[np.sort(rng.choice(len(sub), take, replace=False))])
    return pd.concat(parts).reset_index(drop=True)
