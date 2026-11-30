% DSP_CONFIG  Shared settings for all MATLAB steps. Edit ONLY this file.
%
% MATLAB ONLINE: upload the two sample WAV files below (from data/raw/...) to
% MATLAB Drive, in the same folder as these scripts. 2-3 files are enough for the
% DSP demonstrations; the full dataset stays in Python.

cryFile    = 'cry_esc50_1-187207-A-20.wav';        % a baby-cry clip
noncryFile = 'noncry_vacuum_cleaner_esc50_3-152020-A-36.wav';  % a non-cry clip (EDIT if you upload another)

fsTarget = 16000;     % Hz  - must equal FS_TARGET in python/config.py
fLow     = 450;       % Hz  - take from results/tables/filter_suggestion.json (f_low)
fHigh    = 4600;      % Hz  - take from results/tables/filter_suggestion.json (f_high)
numTaps  = 101;       % odd length -> Type I linear-phase FIR (same as FIR_NUMTAPS)

outDir = fullfile(pwd,'figures');  tabDir = fullfile(pwd,'tables');
if ~isfolder(outDir), mkdir(outDir); end
if ~isfolder(tabDir), mkdir(tabDir); end

% ---- helper: load a file as mono (document this conversion in the report) ----
loadMono = @(f) deal(mean(audioread(f),2), audioinfo(f).SampleRate);
% usage:  [x, fs] = loadMono(cryFile);
%
% Needs: Signal Processing Toolbox (fir1, freqz, grpdelay, zplane, tf2zpk, resample).
% Symbolic Math Toolbox is optional (only used for the symbolic H(z) display).
