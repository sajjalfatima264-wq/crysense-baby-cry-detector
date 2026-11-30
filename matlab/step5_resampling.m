%% STEP 5 - Resampling to a common sample rate (with anti-alias filtering)
clear; clc; close all; dsp_config;

files = {cryFile, noncryFile};
for i = 1:numel(files)
    [x, fs0] = loadMono(files{i});
    x = x / max(abs(x));

    % MATLAB's resample() applies an anti-aliasing low-pass FIR before decimation
    g = gcd(fsTarget, fs0); p = fsTarget/g; q = fs0/g;   % exact integer ratio, e.g. 16000/44100 = 160/441
    y = resample(x, p, q);
    fprintf('%s: %d Hz -> %d Hz  (p/q = %d/%d), %d -> %d samples\n', ...
            files{i}, fs0, fsTarget, p, q, numel(x), numel(y));

    % Spectra before / after
    [p0, f0] = pwelch(x, hann(2048), 1024, 4096, fs0);
    [p1, f1] = pwelch(y, hann(2048), 1024, 4096, fsTarget);
    figure;
    subplot(2,1,1); plot((0:numel(x)-1)/fs0, x, (0:numel(y)-1)/fsTarget, y); legend('original','resampled');
    xlabel('s'); title(sprintf('%s - waveform before/after', strrep(files{i},'_','\_')));
    subplot(2,1,2); plot(f0/1000, 10*log10(p0), f1/1000, 10*log10(p1)); grid on; xlim([0 fs0/2000]);
    legend('original','resampled'); xlabel('kHz'); ylabel('dB'); title('Spectrum before/after');
    exportgraphics(gcf, fullfile(outDir, sprintf('step5_resampling_%d.png', i)), 'Resolution', 200);

    % How much energy lived above the new Nyquist? (this is what the anti-alias filter must remove)
    above = sum(p0(f0 > fsTarget/2)) / sum(p0);
    fprintf('   energy above the new Nyquist (%d Hz) in the original: %.3f %%\n', fsTarget/2, 100*above);
end
% Report: state original & new sampling frequencies, and explain why anti-alias filtering
% is required BEFORE downsampling (content above fs_new/2 would fold into the baseband).
