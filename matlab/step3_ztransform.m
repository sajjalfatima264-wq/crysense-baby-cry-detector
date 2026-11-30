%% STEP 3 - Z-transform analysis
%  H(z) = sum_{k=0}^{N-1} b_k z^{-k} = B(z)/A(z) with A(z) = 1  (FIR)
clear; clc; close all; dsp_config;

b = fir1(numTaps-1, [fLow fHigh]/(fsTarget/2), 'bandpass', hamming(numTaps));
a = 1;

%% Transfer function (first terms printed; the full polynomial has N terms)
fprintf('H(z) = %.4g z^0 + %.4g z^-1 + %.4g z^-2 + ... + %.4g z^-%d\n', ...
        b(1), b(2), b(3), b(end), numTaps-1);
fprintf('Denominator A(z) = 1  ->  no feedback, all poles are at z = 0.\n');

% Optional symbolic display (Symbolic Math Toolbox)
try
    syms z
    Hsym = sum(vpa(b(1:6),4) .* z.^(-(0:5)));
    disp('First six terms of H(z):'); pretty(Hsym);
catch
    disp('(Symbolic Math Toolbox not available - skipped symbolic display.)');
end

%% Zeros and poles
[zr, pl, k] = tf2zpk(b, a);
fprintf('Number of zeros: %d,  number of poles: %d (all at z = 0, multiplicity %d)\n', ...
        numel(zr), numel(pl), numTaps-1);
fprintf('Gain k = %.4g\n', k);

figure; zplane(b, a); grid on
title(sprintf('Pole-zero plot, FIR band-pass (%d taps)', numTaps));
exportgraphics(gcf, fullfile(outDir,'step3_pole_zero.png'), 'Resolution', 200);

%% Stability & causality
%  Stable    : BIBO stable <=> ROC includes the unit circle. All poles are at 0 (|p| = 0 < 1)
%              and the impulse response has finite length -> sum|h[n]| < inf.
%  Causal    : h[n] = 0 for n < 0 -> ROC is |z| > 0 (exterior of the outermost pole).
fprintf('max |pole| = %.3g  -> %s\n', max(abs(pl)), ...
        ternary(max(abs(pl)) < 1, 'inside unit circle: STABLE', 'NOT stable'));
fprintf('sum |h[n]| = %.4f (finite)\n', sum(abs(b)));

%% Link to the frequency response: H(e^{jw}) = H(z) evaluated on |z| = 1
[H, w] = freqz(b, a, 2048, fsTarget);
figure; plot(w, 20*log10(abs(H)+eps)); grid on; ylim([-90 5]);
xlabel('Frequency (Hz)'); ylabel('|H| (dB)'); title('H(z) on the unit circle');
exportgraphics(gcf, fullfile(outDir,'step3_response_from_Hz.png'), 'Resolution', 200);

function out = ternary(c, a, b)
    if c, out = a; else, out = b; end
end
