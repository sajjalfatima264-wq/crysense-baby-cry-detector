"""
Organise downloads into data/raw/{baby_cry,non_cry} with consistent file names and
write metadata/recordings.csv (source, licence, duration, sample rate, notes).

Naming:  cry_esc50_<orig>.wav | noncry_<category>_esc50_<orig>.wav | cry_donateacry_###.wav

Usage:
    python 02_build_dataset.py
    python 02_build_dataset.py --donate-n 60    # add 60 Donate-a-Cry clips as an EXTERNAL cry-recall set
"""
import argparse, shutil
import numpy as np
import pandas as pd

import config as C
import utils as U

LIC_ESC = "CC BY-NC (ESC-50); per-clip Freesound licences listed in the ESC-50 README"
LIC_DAC = "ODbL 1.0 (database) / DbCL 1.0 (contents)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=C.PER_CLASS_DEFAULT)
    ap.add_argument("--donate-n", type=int, default=0)
    a = ap.parse_args()

    meta = U.load_esc50_meta()
    sel = U.select_esc50(meta, per_class=a.per_class)
    rows = []
    for r in sel.itertuples():
        src = C.DOWNLOADS / "esc50" / "audio" / r.filename
        is_cry = r.category == C.CRY_CATEGORY
        stem = r.filename[:-4]
        name = f"cry_esc50_{stem}.wav" if is_cry else f"noncry_{r.category}_esc50_{stem}.wav"
        dst = (C.RAW_CRY if is_cry else C.RAW_NONCRY) / name
        shutil.copy2(src, dst)
        rows.append(dict(filename=name, label=int(is_cry),
                         **{"class": "baby_cry" if is_cry else "non_cry"},
                         category=r.category, source="ESC-50", source_id=r.src_file,
                         licence=LIC_ESC, fold=int(r.fold), orig_name=r.filename,
                         notes="5 s clip extracted from a Freesound recording"))

    if a.donate_n:
        files = sorted((C.DOWNLOADS / "donateacry").rglob("*.wav"))
        rng = np.random.RandomState(C.RANDOM_SEED)
        pick = [files[i] for i in np.sort(rng.choice(len(files), min(a.donate_n, len(files)), replace=False))]
        # Donate-a-Cry holds ONLY cries (no non-cry from the same recording chain), so mixing it
        # into train/test would let a model learn "which dataset" instead of "crying".
        # It is therefore kept as fold 0 = EXTERNAL cry set: used only to check recall.
        folds = np.zeros(len(pick), dtype=int)
        for n, (f, fold) in enumerate(zip(pick, folds), 1):
            name = f"cry_donateacry_{n:03d}.wav"
            shutil.copy2(f, C.RAW_CRY / name)
            rows.append(dict(filename=name, label=1, **{"class": "baby_cry"},
                             category="crying_baby", source="Donate-a-Cry", source_id=f.stem,
                             licence=LIC_DAC, fold=int(fold), orig_name=f.name,
                             notes=f"self-tagged cause: {f.parent.name}; phone recording"))

    df = pd.DataFrame(rows)
    infos = []
    for r in df.itertuples():
        p = (C.RAW_CRY if r.label else C.RAW_NONCRY) / r.filename
        infos.append(U.audio_info(p))
    df = pd.concat([df, pd.DataFrame(infos)], axis=1)
    df.to_csv(C.META_CSV, index=False)

    print(df.groupby(["class", "source"]).size().rename("n_files").to_string())
    print("\nSample rates present:", sorted(df.sample_rate.unique()))
    print(f"Metadata written to {C.META_CSV}")
    if df.source.nunique() > 1:
        print("\n[!] Donate-a-Cry clips are fold 0 = external cry-recall check only (never used to tune/train).\n"
              "    They are 8 kHz phone recordings; set FS_TARGET = 8000 in config.py for a bandwidth-fair check.")


if __name__ == "__main__":
    main()
