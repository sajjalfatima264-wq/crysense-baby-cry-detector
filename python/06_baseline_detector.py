"""
STEP 7 - Features + transparent threshold detector (the DSP baseline).

Pipeline per clip:  resampled (or resampled+FIR-filtered) -> peak-normalise ->
1-s segments -> 25 ms frames -> RMS, spectral centroid, ZCR -> segment summary ->
rule: active_ratio >= A  AND  centroid in [C_LO, C_HI]  AND  ZCR in [Z_LO, Z_HI]

Thresholds are tuned on DEV folds only (candidate values = percentiles of the dev cry
segments); the TEST folds are used once for the final numbers.
Runs 2 audio variants (resampled only / resampled + FIR) x 2 rules (v1 = RMS+centroid+ZCR as in
the plan; v2 = v1 + spectral flatness, added after the v1 error analysis) so the report can say
whether the FIR filter and the extra feature actually help.

Outputs (results/tables/): baseline_metrics.csv, baseline_thresholds.json,
baseline_false_positives_by_category.csv, segments_<variant>.csv
Caveat: segment labels are inherited from the clip (weak labels) - a "cry" clip can
contain quiet gaps that count as missed detections.
"""
import itertools, json, time
import numpy as np
import pandas as pd

import config as C
import utils as U


def tune(dev, use_flatness=False):
    cry = dev[(dev.label == 1) & dev.cen_mean.notna()]
    pct = lambda col, qs: [float(np.percentile(cry[col], q)) for q in qs]
    grid = dict(A=[0.2, 0.4, 0.6],
                C_LO=pct("cen_mean", [0, 5, 10, 20]), C_HI=pct("cen_mean", [80, 90, 95, 100]),
                Z_LO=pct("zcr_mean", [0, 5, 10, 20]), Z_HI=pct("zcr_mean", [80, 90, 95, 100]))
    if use_flatness:
        grid["F_HI"] = pct("flat_mean", [60, 80, 90, 100])
    best, best_key = None, (-1, -1)
    for vals in itertools.product(*grid.values()):
        p = dict(zip(grid, vals))
        m = U.binary_metrics(dev.label, U.rule_predict(dev, p))
        feasible = m["fpr"] <= C.FPR_MAX_FOR_TUNING
        key = (1 if feasible else 0, m["f1"] if feasible else -m["fpr"])
        if key > best_key:
            best, best_key = p, key
    return best


def keep_before_fix_copy():
    """Session 8: the first time this runs after the in-band flatness fix, save the old
    results as *_before_fix so the report can show before vs after. Never overwritten."""
    for name in ("baseline_metrics.csv", "baseline_thresholds.json",
                 "baseline_false_positives_by_category.csv"):
        old = C.TAB_DIR / name
        backup = C.TAB_DIR / name.replace(".", "_before_fix.", 1)
        if old.exists() and not backup.exists():
            backup.write_bytes(old.read_bytes())
            print(f"Saved previous results as {backup.name}")


def main():
    keep_before_fix_copy()
    meta = pd.read_csv(C.META_CSV)
    all_rows, thr_out, fp_tabs = [], {}, []
    for audio, rule in itertools.product(("resampled", "filtered"), ("v1_3feat", "v2_+flatness")):
        variant = f"{audio}|{rule}"
        seg = U.build_segment_table(meta, audio, audio) if rule == "v1_3feat" else seg
        if rule == "v1_3feat":
            seg.to_csv(C.TAB_DIR / f"segments_{audio}.csv", index=False)
        dev = seg[seg.fold.isin(C.DEV_FOLDS)].reset_index(drop=True)
        test = seg[seg.fold.isin(C.TEST_FOLDS)].reset_index(drop=True)
        p = tune(dev, use_flatness=(rule != "v1_3feat"))
        thr_out[variant] = p

        t0 = time.perf_counter()
        pred = U.rule_predict(test, p)
        lat_ms = 1000 * (time.perf_counter() - t0) / max(len(test), 1)
        m = U.binary_metrics(test.label, pred)
        m.update(variant=variant, n_test_segments=len(test), rule_latency_ms_per_segment=lat_ms,
                 dev_f1=U.binary_metrics(dev.label, U.rule_predict(dev, p))["f1"])
        all_rows.append(m)

        # false-positive analysis by non-cry category (the honest part of the evaluation)
        t = test.assign(pred=pred)
        fp = (t[t.label == 0].groupby("category")
                .agg(n_segments=("pred", "size"), false_positives=("pred", "sum")))
        fp["fp_rate"] = fp.false_positives / fp.n_segments
        fp["variant"] = variant
        fp_tabs.append(fp.reset_index())

        ext = seg[seg.fold == 0]                      # external Donate-a-Cry cries (if added)
        if len(ext):
            m["external_cry_recall"] = float(U.rule_predict(ext, p).mean())
            m["n_external_segments"] = len(ext)

    out = pd.DataFrame(all_rows)
    cols = ["variant", "n_test_segments", "tp", "fp", "tn", "fn", "accuracy", "precision", "recall",
            "f1", "fpr", "dev_f1", "rule_latency_ms_per_segment"]
    out = out[cols + [c for c in ("external_cry_recall", "n_external_segments") if c in out]]
    out.to_csv(C.TAB_DIR / "baseline_metrics.csv", index=False)
    pd.concat(fp_tabs).to_csv(C.TAB_DIR / "baseline_false_positives_by_category.csv", index=False)
    (C.TAB_DIR / "baseline_thresholds.json").write_text(json.dumps(thr_out, indent=2))

    pd.set_option("display.width", 200)
    print("\nTEST-set results (rule-based baseline)")
    print(out.round(3).to_string(index=False))
    print("\nThresholds:", json.dumps(thr_out, indent=1))
    fpt = pd.concat(fp_tabs)
    for v in ("resampled|v1_3feat", "filtered|v2_+flatness"):
        print(f"\nWorst false-positive categories ({v}):")
        print(fpt[fpt.variant == v].sort_values("fp_rate", ascending=False).head(5).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
