# Baby Cry Detector - DSP course project (BSCE23042)

Python = data handling, features, baseline decision rule, evaluation.
MATLAB Online = the lecturer's DSP methodology (LTI system, Z-transform, Nyquist, resampling, FIR design).

## Where to run what

| Part | Tool | Why |
|---|---|---|
| `python/` scripts | **VS Code (local)** | Main workflow. Easy to debug, files stay on your laptop. |
| `notebooks/colab_baby_cry_runner.ipynb` | Google Colab | Backup if local install/laptop is a problem. Keep the folder on Drive. |
| `matlab/` scripts | **MATLAB Online** | Needs MATLAB + Signal Processing Toolbox. Not runnable in Colab or VS Code. |

## Setup (VS Code)
```
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
cd python
python run_all.py               # or run the numbered scripts one by one
```

## Run order and what each script produces

| Script | Methodology step | Output |
|---|---|---|
| `01_download_data.py` | dataset sourcing | `data/downloads/` (only needed clips, ~70 MB) |
| `02_build_dataset.py` | dataset organisation | `data/raw/...`, `metadata/recordings.csv` |
| `03_explore_audio.py` | **Step 1** | summary table, waveforms, spectrograms, average spectra, data-driven filter band |
| `matlab/step2_lti_system.m` | **Step 2** | impulse response, difference equation, linearity/time-invariance tests |
| `matlab/step3_ztransform.m` | **Step 3** | H(z), pole-zero plot, stability/causality |
| `matlab/step4_sampling_nyquist.m`, `python/04_resample_demo.py` | **Step 4** | Nyquist, aliasing demonstrations |
| `matlab/step5_resampling.m`, `python/04_resample_demo.py` | **Step 5** | resampling with anti-alias filter |
| `matlab/step6_fir_design.m`, `python/05_filter_dataset.py` | **Step 6** | FIR design, `freqz`, group delay, batch-filtered dataset |
| `06_baseline_detector.py` | **Step 7** | features, thresholds tuned on dev folds, test metrics, false positives by category |
| `07_ml_comparison.py` (optional) | Step 7 extension | RF / SVM on the same features + size & latency |
| `08_report_figures.py` | **Step 8** | original vs filtered, detector output, confusion matrices |
| `09_demo_detect.py <file.wav>` | Demo | prints "Baby crying" / "No baby crying" for each 1-s segment of any WAV |

Do 03 first, then update `fLow`/`fHigh` in `matlab/dsp_config.m` from `results/tables/filter_suggestion.json`.
MATLAB writes `fir_coeffs_matlab.csv`; copy it to `results/tables/` and re-run `05_filter_dataset.py` to cross-check MATLAB vs Python coefficients.

MATLAB Online: upload the `matlab/` scripts plus 2-3 WAV files (one cry, one non-cry) to MATLAB Drive and set their names in `dsp_config.m`.

## Datasets used (check licence/attribution before putting audio in a report)
* **ESC-50** - https://github.com/karolpiczak/ESC-50 - CC BY-NC. Classes used: `crying_baby` + household / confusable sounds. Per-clip Freesound licences are in its README.
* **Donate-a-Cry** (optional, external cry check) - https://github.com/gveres/donateacry-corpus - ODbL 1.0, cries only, 8 kHz, labels self-tagged by parents.
* More non-cry material (fan, TV...) - https://freesound.org - licence varies per sound; record creator, URL and licence in `metadata/recordings.csv`.
* Not used for the pilot but relevant: ICSD (cry + snoring, with non-cry) https://github.com/QingyuLiu0521/ICSD/ ; UrbanSound8K https://zenodo.org/record/1203745 (6 GB, no baby-cry class).

## Results so far are a baseline - read these caveats
* Labels are **clip-level** (weak). A cry clip contains pauses, which count as misses.
* ESC-50 has only 40 cry clips: numbers are for a workflow demo, not for robust claims.
* Split is source-level (ESC-50 folds); thresholds are tuned on folds 1-3 only, final numbers on folds 4-5.
* Donate-a-Cry has no non-cry class, so it is never used for training/testing, only as an external recall check (`--donate-n`, fold 0). If you use it, set `FS_TARGET = 8000` so both sources have the same bandwidth.
* Academic prototype. Not a safety or medical device.
