%% STEP 4 - Sampling and the Nyquist condition
clear; clc; close all; dsp_config;

%% (a) Synthetic demonstration: a 3 kHz tone sampled correctly and incorrectly
f0 = 3000;  T = 0.01;
for fs = [16000 4000]
    t  = 0:1/fs:T;
    xs = sin(2*pi*f0*t);
    N  = 4096; X = abs(fft(xs, N)); fax = (0:N/2-1)*fs/N;
    figure;
    subplot(2,1,1); stem(t*1000, xs, 'filled', 'MarkerSize', 3); xlabel('ms'); ...
        title(sprintf('3 kHz tone sampled at fs = %d Hz (Nyquist = %d Hz)', fs, fs/2));
    subplot(2,1,2); plot(fax, X(1:N/2)); xlabel('Hz'); ylabel('|X|');
    [~, im] = max(X(1:N/2));
    title(sprintf('apparent frequency = %.0f Hz', fax(im)));
    exportgraphics(gcf, fullfile(outDir, sprintf('step4_tone_fs%d.png', fs)), 'Resolution', 200);
end
% Expected: fs = 4000 Hz < 2*f0 -> the tone aliases to |f0 - fs| = 1000 Hz.

%% (b) Real signal: where is the highest frequency content that matters?
[x, fs0] = loadMono(cryFile);
x = x / max(abs(x));
[pxx, f] = pwelch(x, hann(2048), 1024, 4096, fs0);
cumE = cumsum(pxx)/sum(pxx);
f50 = f(find(cumE >= 0.50, 1)); f90 = f(find(cumE >= 0.90, 1));
f99 = f(find(cumE >= 0.99, 1));
fprintf('Cry clip: 50%% of energy below %.0f Hz, 90%% below %.0f Hz, 99%% below %.0f Hz\n', f50, f90, f99);
fprintf('Nyquist needs fs >= 2*f99 = %.0f Hz  -> chosen fsTarget = %d Hz (%s)\n', 2*f99, fsTarget, ...
        ternary(fsTarget >= 2*f99, 'OK', 'below 99%-energy requirement'));
figure; plot(f/1000, 10*log10(pxx)); grid on; xlabel('kHz'); ylabel('dB');
xline(fsTarget/2000, 'r--', 'new Nyquist'); xlim([0 12]);
title('Spectrum of the cry clip at its native sampling rate');
exportgraphics(gcf, fullfile(outDir,'step4_cry_spectrum_nyquist.png'), 'Resolution', 200);

%% (c) Intentional under-sampling of the real signal
M = 8;                                            % drop to fs0/M (~5.5 kHz for 44.1 kHz)
xbad = x(1:M:end);                                % NO anti-alias filter -> aliasing
xgood = decimate(x, M, 'fir');                    % anti-alias FIR, then downsample
fsNew = fs0/M;
[pb, fb] = pwelch(xbad,  hann(512), 256, 2048, fsNew);
[pg, fg] = pwelch(xgood, hann(512), 256, 2048, fsNew);
figure; plot(fg, 10*log10(pg), fb, 10*log10(pb)); grid on; legend('anti-aliased','naive (aliased)');
xlabel('Hz'); ylabel('dB'); title(sprintf('Decimation by %d -> fs = %.0f Hz', M, fsNew));
exportgraphics(gcf, fullfile(outDir,'step4_aliasing_real_signal.png'), 'Resolution', 200);

function out = ternary(c, a, b)
    if c, out = a; else, out = b; end
end
