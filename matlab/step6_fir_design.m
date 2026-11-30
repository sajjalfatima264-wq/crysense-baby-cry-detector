%% STEP 6 - FIR filter design, justified by measured data
%  Compares window-method designs (Hamming vs Kaiser) and the Parks-McClellan (firpm)
%  equiripple design for the same pass-band. Use the pass-band suggested by the data
%  (python 03_explore_audio.py -> results/tables/filter_suggestion.json).
clear; clc; close all; dsp_config;

nyq = fsTarget/2;  trans = 300;                        % transition width (Hz)
% 1) window method, Hamming
b1 = fir1(numTaps-1, [fLow fHigh]/nyq, 'bandpass', hamming(numTaps));
% 2) window method, Kaiser (beta chosen for ~60 dB stop-band attenuation)
b2 = fir1(numTaps-1, [fLow fHigh]/nyq, 'bandpass', kaiser(numTaps, 5.65));
% 3) Parks-McClellan equiripple (needs more taps for the same transition width)
Nfirpm = numTaps - 1;
fe = [0 fLow-trans fLow fHigh fHigh+trans nyq]/nyq;
b3 = firpm(Nfirpm, fe, [0 0 1 1 0 0]);

designs = {b1,'Hamming window'; b2,'Kaiser window'; b3,'Parks-McClellan'};
figure; hold on
for i = 1:3
    [H, w] = freqz(designs{i,1}, 1, 4096, fsTarget);
    plot(w, 20*log10(abs(H)+eps), 'DisplayName', designs{i,2});
end
ylim([-100 5]); grid on; legend; xlabel('Frequency (Hz)'); ylabel('|H| (dB)');
xline([fLow fHigh], 'k--', 'HandleVisibility','off');
title('Magnitude response: three FIR designs, same pass-band');
exportgraphics(gcf, fullfile(outDir,'step6_design_comparison.png'), 'Resolution', 200);

%% Chosen design (Hamming, as in the Python pipeline) - full inspection
b = b1;
[H, w] = freqz(b, 1, 4096, fsTarget);
[gd, wg] = grpdelay(b, 1, 4096, fsTarget);
figure;
subplot(3,1,1); plot(w, 20*log10(abs(H)+eps)); ylim([-90 5]); grid on; ylabel('dB'); title('Magnitude');
subplot(3,1,2); plot(w, unwrap(angle(H))); grid on; ylabel('rad'); title('Phase (linear)');
subplot(3,1,3); plot(wg, gd); grid on; ylabel('samples'); xlabel('Hz');
title(sprintf('Group delay = %g samples (= (N-1)/2 for a symmetric FIR)', (numTaps-1)/2));
exportgraphics(gcf, fullfile(outDir,'step6_chosen_filter_response.png'), 'Resolution', 200);

%% Measured design parameters (copy into the report)
mag = 20*log10(abs(H)+eps);
tw = 3.3*fsTarget/numTaps;                             % Hamming transition width rule of thumb
inb  = w >= fLow + tw/2 & w <= fHigh - tw/2;
stop = w <= max(fLow - tw/2, 0) | w >= fHigh + tw/2;
fprintf('Design: fir1/Hamming, %d taps, band %d-%d Hz, fs=%d Hz\n', numTaps, fLow, fHigh, fsTarget);
fprintf('Passband ripple (inside transition-adjusted band): %.2f dB\n', max(mag(inb)) - min(mag(inb)));
fprintf('Minimum stop-band attenuation: %.1f dB\n', -max(mag(stop)));
fprintf('Group delay: %g samples = %.2f ms\n', (numTaps-1)/2, 1000*(numTaps-1)/2/fsTarget);

%% Apply to a cry clip and a non-cry clip, compare spectra
for i = 1:2
    f = {cryFile, noncryFile};  [x, fs0] = loadMono(f{i});
    x = resample(x/max(abs(x)), fsTarget, fs0);
    d = (numTaps-1)/2;  y = filter(b, 1, [x; zeros(d,1)]); y = y(d+1:end);
    [p0, f0] = pwelch(x, hann(1024), 512, 2048, fsTarget);
    [p1, f1] = pwelch(y, hann(1024), 512, 2048, fsTarget);
    figure; plot(f0, 10*log10(p0), f1, 10*log10(p1)); grid on; legend('before','after FIR');
    xlabel('Hz'); ylabel('dB'); title(sprintf('Spectrum before/after - %s', strrep(f{i},'_','\_')));
    exportgraphics(gcf, fullfile(outDir, sprintf('step6_before_after_%d.png', i)), 'Resolution', 200);
end
writematrix(b(:), fullfile(tabDir,'fir_coeffs_matlab.csv'));   % copy to python results/tables/ to cross-check
