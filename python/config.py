"""
Central settings for the Baby Cry Detector (DSP course project).
Change values HERE only, so no experiment silently changes settings.
Works in VS Code (run scripts) and in Google Colab (see notebooks/).
"""
from pathlib import Path

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:                    # running inside a notebook cell
    ROOT = Path.cwd()

# ---- folders (match the folder plan in the roadmap) -----------------------
DOWNLOADS   = ROOT / "data" / "downloads"          # untouched downloads
RAW_CRY     = ROOT / "data" / "raw" / "baby_cry"   # original cry recordings
RAW_NONCRY  = ROOT / "data" / "raw" / "non_cry"    # original non-cry recordings
PROCESSED   = ROOT / "data" / "processed"          # resampled / filtered copies
META_CSV    = ROOT / "metadata" / "recordings.csv"
FIG_DIR     = ROOT / "results" / "figures"
TAB_DIR     = ROOT / "results" / "tables"
for _p in (DOWNLOADS, RAW_CRY, RAW_NONCRY, PROCESSED, META_CSV.parent, FIG_DIR, TAB_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ---- dataset selection ----------------------------------------------------
CRY_CATEGORY = "crying_baby"          # ESC-50 class name for infant crying
# Non-cry classes chosen to be household-like or *confusable* with crying
# (cat meows, laughing, coughing, sneezing, siren are spectrally close to cries,
#  so they are "hard negatives" - good for honest false-positive analysis).
NONCRY_CATEGORIES = [
    "vacuum_cleaner", "washing_machine", "keyboard_typing", "mouse_click",
    "door_wood_knock", "clock_alarm", "clock_tick", "can_opening",
    "toilet_flush", "laughing", "coughing", "sneezing", "cat", "siren",
]
PER_CLASS_DEFAULT = 8                 # non-cry clips per category (max 40 in ESC-50)
RANDOM_SEED = 42

# ---- DSP settings (document these in the report) ----------------------------
# Common sample rate. Test run on ESC-50: 99 % of mean cry energy lies below ~7.8 kHz,
# so 16 kHz keeps it (Nyquist 8 kHz). 03_explore_audio.py re-checks this for YOUR data.
# If you add Donate-a-Cry (native 8 kHz, nothing above 4 kHz), set FS_TARGET = 8000 so
# both sources have the same bandwidth - otherwise the classifier can "detect" the
# data source instead of crying. Re-run 03 afterwards to refresh the filter band.
FS_TARGET = 16000
FIR_NUMTAPS = 101         # odd length -> Type I linear-phase FIR
FIR_WINDOW = "hamming"
# Pass-band. Leave None to use results/tables/filter_suggestion.json (data-driven,
# written by 03_explore_audio.py). Set (low, high) in Hz to override manually.
FILTER_BAND_OVERRIDE = None
FALLBACK_BAND = (250.0, 3500.0)   # used ONLY if no suggestion file exists yet

# ---- framing / segmentation -------------------------------------------------
SEG_SECONDS = 1.0         # one decision per 1-second segment
FRAME_MS = 25.0
HOP_MS = 10.0
ACTIVE_RMS = 0.02         # frame is "active" if RMS > this (clip peak-normalised to 1)
SILENCE_PEAK = 1e-4       # segments with peak below this are digital silence -> skipped

# ---- evaluation split (source-level) ----------------------------------------
# ESC-50 folds already keep clips from the same Freesound source in ONE fold.
DEV_FOLDS  = [1, 2, 3]    # tune thresholds / train here
TEST_FOLDS = [4, 5]       # touch ONCE for final numbers
FPR_MAX_FOR_TUNING = 0.20 # tuning prefers rules whose dev false-positive rate is below this
