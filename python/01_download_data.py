"""
Download the datasets (kept untouched in data/downloads/).

  ESC-50   : crying_baby + household / confusable non-cry sounds   (CC BY-NC)
  Donate-a-Cry (optional): extra infant-cry recordings, 8 kHz       (ODbL)

By default only the clips you need are fetched one by one (~ a few MB each),
so you do NOT download the whole 640 MB repository.

Usage:
    python 01_download_data.py                 # pilot: ESC-50 only
    python 01_download_data.py --per-class 20  # more non-cry clips
    python 01_download_data.py --donate        # also fetch Donate-a-Cry (70 MB zip)
    python 01_download_data.py --esc50-zip     # fetch the full ESC-50 zip instead
"""
import argparse, io, shutil, sys, time, urllib.request, zipfile
from pathlib import Path

import config as C
import utils as U

ESC50_ZIP = "https://codeload.github.com/karolpiczak/ESC-50/zip/refs/heads/master"
DONATE_ZIP = "https://codeload.github.com/gveres/donateacry-corpus/zip/refs/heads/master"


def fetch(url, dest, retries=3):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f)
            return
        except Exception as e:                      # network hiccup -> retry
            print(f"   retry {k+1}/{retries} for {dest.name}: {e}")
            time.sleep(2 * (k + 1))
    sys.exit(f"Could not download {url}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=C.PER_CLASS_DEFAULT)
    ap.add_argument("--donate", action="store_true", help="also download Donate-a-Cry")
    ap.add_argument("--esc50-zip", action="store_true", help="download the full ESC-50 zip")
    a = ap.parse_args()

    esc = C.DOWNLOADS / "esc50"
    if a.esc50_zip:
        print("Downloading full ESC-50 zip (~640 MB) ...")
        data = urllib.request.urlopen(ESC50_ZIP, timeout=600).read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for n in z.namelist():
                if n.startswith("ESC-50-master/") and (n.endswith(".wav") or n.endswith("esc50.csv")):
                    t = esc / n.split("ESC-50-master/", 1)[1]
                    t.parent.mkdir(parents=True, exist_ok=True)
                    t.write_bytes(z.read(n))
    else:
        fetch(f"{U.ESC50_RAW}/meta/esc50.csv", esc / "meta" / "esc50.csv")
        sel = U.select_esc50(U.load_esc50_meta(), per_class=a.per_class)
        print(f"Fetching {len(sel)} ESC-50 clips ...")
        for i, fn in enumerate(sel.filename, 1):
            fetch(f"{U.ESC50_RAW}/audio/{fn}", esc / "audio" / fn)
            if i % 25 == 0 or i == len(sel):
                print(f"   {i}/{len(sel)}")

    if a.donate:
        out = C.DOWNLOADS / "donateacry"
        if out.exists() and any(out.rglob("*.wav")):
            print("Donate-a-Cry already present.")
        else:
            print("Downloading Donate-a-Cry (~70 MB) ...")
            data = urllib.request.urlopen(DONATE_ZIP, timeout=600).read()
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for n in z.namelist():
                    if n.endswith(".wav") and "donateacry_corpus_cleaned_and_updated_data" in n:
                        t = out / Path(n).parent.name / Path(n).name   # <cause>/<file>.wav
                        t.parent.mkdir(parents=True, exist_ok=True)
                        t.write_bytes(z.read(n))
    print("Done. Next: python 02_build_dataset.py")


if __name__ == "__main__":
    main()
