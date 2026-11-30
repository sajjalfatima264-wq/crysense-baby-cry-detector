%% STEP 2 - Build the LTI system  (FIR band-pass)
%  The system is  y[n] = sum_{k=0}^{N-1} b_k x[n-k]   (a causal FIR / convolution system)
%  Deliverables: filter coefficients, difference equation, impulse response,
%  numerical proof of linearity & time-invariance, filtered-signal comparison.
clear; clc; close all; dsp_config;

[x, fs0] = loadMono(cryFile);
x = resample(x, fsTarget, fs0);               % common sample rate (see step 5)
x = x / max(abs(x));                          % peak-normalise

%% Coefficients (design details are studied further in step6_fir_design.m)
b = fir1(numTaps-1, [fLow fHigh]/(fsTarget/2), 'bandpass', hamming(numTaps));
writematrix(b(:), fullfile(tabDir,'fir_coeffs_matlab.csv'));   % Python can compare: results/tables/

fprintf('Difference equation:  y[n] = sum_{k=0}^{%d} b_k * x[n-k]\n', numTaps-1);
fprintf('  N = %d taps, band %d-%d Hz, fs = %d Hz\n', numTaps, fLow, fHigh, fsTarget);
fprintf('  first 5 coefficients: %s\n', mat2str(b(1:5), 4));

%% Impulse response  h[n] = b_n   (the system's response to delta[n])
delta = [1; zeros(numTaps+20,1)];
h = filter(b, 1, delta);
figure; stem(0:numel(h)-1, h, 'filled', 'MarkerSize', 3); grid on
xlabel('n'); ylabel('h[n]'); title('Impulse response of the FIR band-pass');
exportgraphics(gcf, fullfile(outDir,'step2_impulse_response.png'), 'Resolution', 200);

%% Linearity test:  T{a x1 + c x2} = a T{x1} + c T{x2}
x1 = x(1:8000); x2 = randn(8000,1); a = 2.5; c = -0.7;
lhs = filter(b,1, a*x1 + c*x2);
rhs = a*filter(b,1,x1) + c*filter(b,1,x2);
fprintf('Linearity:        max |error| = %.2e  (floating-point round-off only)\n', max(abs(lhs-rhs)));

%% Time-invariance test:  T{x[n-n0]} = y[n-n0]
n0 = 137;
xs = [zeros(n0,1); x1];                       % x shifted by n0
y  = filter(b,1,x1);
ys = filter(b,1,xs);
fprintf('Time-invariance:  max |error| = %.2e  (shift n0 = %d)\n', ...
        max(abs(ys(n0+1:end) - y)), n0);

%% Causality: h[n] = 0 for n < 0 because only x[n-k], k>=0, appear in the sum.
%% Filtered-signal comparison (group delay (N-1)/2 samples removed for plotting)
d = (numTaps-1)/2;
yf = filter(b, 1, [x; zeros(d,1)]);  yf = yf(d+1:end);
t = (0:numel(x)-1)'/fsTarget;
figure;
subplot(2,1,1); plot(t, x);  title(sprintf('Original (resampled to %d Hz)', fsTarget)); ylabel('amplitude');
subplot(2,1,2); plot(t, yf); title(sprintf('Filtered %d-%d Hz', fLow, fHigh));   ylabel('amplitude'); xlabel('time (s)');
exportgraphics(gcf, fullfile(outDir,'step2_filtered_vs_original.png'), 'Resolution', 200);
audiowrite(fullfile(tabDir,'cry_filtered_matlab.wav'), yf/max(abs(yf))*0.9, fsTarget);
