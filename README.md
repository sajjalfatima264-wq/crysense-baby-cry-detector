# Baby Cry Detector
 
A digital signal processing system that tells a baby's cry apart from everyday household sounds. It uses a linear-phase FIR band-pass filter, four frequency and energy features, and a transparent threshold rule.
 
Built as the lab project for a **Digital Signal Processing** course, following eight methodology steps from signal analysis to a working detector.
 
**Author:** Sajjal Fatima (BSCE23042)
 
![Detector output: a cry clip flagged in red, a vacuum cleaner never flagged](results/figures/step8_detection_output.png)
 
---
 
## Results at a glance
 
| | Value |
|---|---|
| Best detector | Rule v2 (resampled audio + spectral flatness) |
| F1 score | **0.643** (precision 0.600, recall 0.692) |
| False-alarm rate | 0.237 |
| Improvement from error analysis | F1 0.560 → 0.643, false alarms 35% → 24% |
| Filter | 101-tap Hamming FIR, 450–4600 Hz, 0.05 dB ripple, 48.6 dB stop band |
| MATLAB vs Python filter | identical (max coefficient difference 1.1 × 10⁻¹⁶) |
| Speed | ≈ 0.03 ms per 1-second segment |
 
All scores are on held-out test data (ESC-50 folds 4–5) that was never used for tuning.
 
---
 
## How it works
 
```
44.1 kHz audio ──► resample to 16 kHz ──► FIR band-pass ──► 1 s segments ──► features ──► rule ──► "Baby crying" / "No baby crying"
                  (anti-aliased)         450–4600 Hz        25 ms frames    active ratio
                                                                            centroid
                                                                            zero-crossing rate
                                                                            spectral flatness
```
 
1. **Sampling rate from the data.** 99% of cry energy lies below about 7.75 kHz, so 16 kHz (Nyquist 8 kHz) keeps it.
2. **Pass band from the data.** The central 90% of cry energy lies between 450 and 4600 Hz.
3. **Features per 1-second segment.**
   - Active ratio: cries come in loud bursts.
   - Spectral centroid: cries sit in the middle frequencies.
   - Zero-crossing rate: separates tonal sounds from hiss.
   - Spectral flatness: cries are harmonic, machines are noise-like.
4. **Decision rule.** A segment is a cry only when every feature falls inside thresholds tuned on development data.
---
 
## Methodology
 
| Step | What | Tool | Files |
|---|---|---|---|
| 1 | Acquire and analyse | Python | `python/01–03_*.py` |
| 2 | Build the LTI system | MATLAB | `matlab/step2_lti_system.m` |
| 3 | Z-transform analysis | MATLAB | `matlab/step3_ztransform.m` |
| 4 | Sampling and Nyquist | MATLAB + Python | `matlab/step4_sampling_nyquist.m`, `python/04_resample_demo.py` |
| 5 | Resampling | MATLAB + Python | `matlab/step5_resampling.m`, `python/04–05_*.py` |
| 6 | FIR filter design and analysis | MATLAB + Python | `matlab/step6_fir_design.m`, `python/05_filter_dataset.py` |
| 7 | Apply and decide | Python | `python/06_baseline_detector.py`, `python/07_ml_comparison.py` |
| 8 | Image result | Python | `python/08_report_figures.py` |
 
### Key findings per step
 
- **Step 2, LTI:** linearity error 1.78 × 10⁻¹⁵ and time-invariance error 9.71 × 10⁻¹⁷. Both are floating-point round-off.
- **Step 3, Z-transform:** all 100 poles are at z = 0 and Σ|h[n]| = 2.49, so the filter is always stable.
- **Step 4, Nyquist:** a 3 kHz tone sampled at 4 kHz aliases to 1 kHz. Naive decimation of a real cry adds 5–10 dB of folded energy.
- **Step 5, Resampling:** only 0.14% of a cry's energy lies above 8 kHz, against 3.85% for a vacuum cleaner. Anti-aliasing matters most for broadband noise.
- **Step 6, FIR design:** Hamming was chosen over Kaiser and Parks–McClellan. Parks–McClellan has sharper edges but only about 39 dB of attenuation.
<p align="center">
  <img src="results/figures/matlab/step3_pole_zero.png" width="38%" alt="Pole-zero plot">
  <img src="results/figures/matlab/step6_design_comparison.png" width="48%" alt="Three FIR designs compared">
</p>
---
 
## Results
 
### Rule-based detector (test set)
 
| Variant | Precision | Recall | F1 | False-alarm rate |
|---|---|---|---|---|
| **Resampled, v2 (+ flatness)** | 0.600 | 0.692 | **0.643** | 0.237 |
| Filtered, v2 (+ flatness) | 0.535 | 0.590 | 0.561 | 0.265 |
| Resampled, v1 (3 features) | 0.548 | 0.513 | 0.530 | 0.217 |
| Filtered, v1 (3 features) | 0.409 | 0.346 | 0.375 | 0.258 |
 
![Confusion matrices](results/figures/step8_confusion_matrix.png)
 
### Improvement from error analysis: the flatness fix
 
The first run tuned the spectral-flatness threshold to 0.00014, which is effectively zero. Flatness is the geometric mean of the power spectrum divided by the arithmetic mean. The near-empty frequency bins outside the pass band pulled the geometric mean to zero for every sound, so band-passed white noise scored 0.001, the same as a pure tone.
 
The fix measures flatness **only inside the 450–4600 Hz pass band**. Band-passed noise now scores 0.56.
 
| Resampled, v2 | Before | After |
|---|---|---|
| F1 | 0.560 | **0.643** |
| False-alarm rate | 0.349 | **0.237** |
| False alarms (segments) | 53 | 36 |
 
The v1 rules don't use flatness and gave identical results before and after. That confirms the fix changed nothing else. The original results are kept in `results/tables/*_before_fix.*`.
 
### What the errors show
 
- **Flatness removes machine false alarms.** With it, vacuum cleaners and toilet flushes drop out of the worst five categories.
- **Remaining false alarms are vocal and tonal sounds:** cat 81%, laughing 67%, coughing 45%. These are harmonic, like a real cry.
- **The FIR filter did not improve the rule detector.** After band-passing, every sound's energy sits in the same band, so features that measure *where* energy lies become more alike across classes.
### Comparison with machine learning (same features, same split)
 
| Model | Recall | F1 | Size |
|---|---|---|---|
| Random Forest (filtered) | 0.846 | 0.754 | 773 kB |
| SVM, RBF (resampled) | 0.859 | 0.740 | 20 kB |
| Best rule | 0.692 | 0.643 | < 1 kB |
 
The learned models reach about 0.1 higher F1. The rule stays the primary detector because every threshold can be explained and justified from the signal analysis.
 
---
 
## Dataset
 
152 five-second clips (44.1 kHz, mono) from **[ESC-50](https://github.com/karolpiczak/ESC-50)**:
 
| Class | Categories | Clips |
|---|---|---|
| Baby cry | crying_baby | 40 |
| Household | vacuum cleaner, washing machine, keyboard typing, mouse click, door knock, clock alarm, clock tick, can opening, toilet flush | 72 |
| Confusable | laughing, coughing, sneezing, cat, siren | 40 |
 
- **Split:** thresholds were tuned on folds 1–3 and tested once on folds 4–5. ESC-50 folds keep clips from the same recording together, so no recording appears in both.
- **Inventory:** every clip's source, licence and fold is listed in `metadata/recordings.csv`.
- **Not in this repository:** the audio files. Run `01_download_data.py` to fetch them, about 70 MB.
---
 
## Repository structure
 
```
baby-cry-detector/
├── python/                 # full pipeline, detector and demo (steps 1, 4–8)
│   ├── config.py           # all settings in one place
│   ├── utils.py            # audio I/O, resampling, FIR, features, metrics
│   ├── 01_download_data.py … 08_report_figures.py
│   ├── 09_demo_detect.py   # run the detector on any WAV file
│   └── run_all.py          # runs 01–08 in order
├── matlab/                 # DSP analysis (steps 2–6)
│   ├── dsp_config.m        # shared settings
│   └── step2_lti_system.m … step6_fir_design.m
├── results/
│   ├── figures/            # Python figures
│   │   └── matlab/         # MATLAB figures
│   └── tables/             # metrics, thresholds, features, filter coefficients
├── metadata/recordings.csv # dataset inventory with licences
├── notebooks/              # Google Colab runner (optional)
└── requirements.txt
```
 
---
 
## Getting started
 
### Requirements
 
- Python 3.10 or newer
- MATLAB with the Signal Processing Toolbox, for steps 2–6 (MATLAB Online works)
### Python pipeline
 
```bash
git clone <this-repository-url>
cd baby-cry-detector
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd python
python run_all.py                  # downloads the data and runs steps 01–08
```
 
Figures are written to `results/figures/` and tables to `results/tables/`.
 
> **macOS:** if the download fails with `CERTIFICATE_VERIFY_FAILED`, run `Install Certificates.command` from your Python folder in Applications, then try again.
 
### MATLAB (steps 2–6)
 
1. Upload the six files in `matlab/` to one folder in MATLAB Drive.
2. Upload one cry clip and one non-cry clip from `data/raw/`. Use the original 44.1 kHz files, not `data/processed/`.
3. Set `cryFile` and `noncryFile` in `dsp_config.m`.
4. Run `step2_lti_system` through `step6_fir_design` in order. Figures go to `figures/` and the filter coefficients to `tables/fir_coeffs_matlab.csv`.
To cross-check MATLAB against Python, copy `fir_coeffs_matlab.csv` into `results/tables/` and rerun `python 05_filter_dataset.py`.
 
### Demo
 
```bash
cd python
python 09_demo_detect.py ../data/raw/baby_cry/cry_esc50_1-187207-A-20.wav
```
 
Example output:
 
```
  time (s)  centroid Hz     ZCR  flatness  decision
   0-1            1290   0.108     0.007  No baby crying
   1-2            1514   0.118     0.005  Baby crying
   2-3            1074   0.099     0.012  No baby crying
   3-4            1609   0.182     0.013  Baby crying
   4-5            1080   0.107     0.003  No baby crying
 
Overall: BABY CRYING DETECTED  (2 of 5 segments flagged)
```
 
---
 
## Limitations
 
- **Small dataset.** Only 40 cry clips (78 test segments), so the results demonstrate the method rather than real-world accuracy.
- **Clip-level labels.** Pauses inside a cry clip count as "cry", so some misses are labelling artefacts.
- **Single source.** All recordings come from ESC-50 and Freesound. Real monitors face room echo, distance and microphone noise.
- **Vocal confusers.** Cats and laughter need features that track pitch over time.
- **Academic prototype.** This is not a safety or medical device.
---
 
## References
 
1. K. J. Piczak, "ESC: Dataset for Environmental Sound Classification," *Proc. 23rd ACM International Conference on Multimedia*, 2015, pp. 1015–1018.
2. A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed., Pearson, 2010.
3. P. Virtanen et al., "SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python," *Nature Methods*, vol. 17, pp. 261–272, 2020.
## Data licence
 
The ESC-50 dataset is licensed **CC BY-NC**, and its clips come from [Freesound](https://freesound.org) under per-clip Creative Commons licences listed in the ESC-50 repository. This repository contains no audio. The download script fetches it from the original source.
 
