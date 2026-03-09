%% Simulink Integration Helper
% This script shows how to connect the GAN fault detection system
% to a Simulink model's output signals.
%
% Usage:
%   1. Run your Simulink model and log signals to workspace
%   2. Run this script to analyse the logged signals
%   3. View anomaly detection results

%% ─── SETUP ──────────────────────────────────────────────────────────────────
clear; clc;

project_root = 'C:\Users\asaug\Documents\GAN_Control_System';

% Configure Python
try
    pyenv('Version', fullfile(project_root, '.venv', 'Scripts', 'python.exe'));
catch
end

if count(py.sys.path, project_root) == 0
    insert(py.sys.path, int32(0), project_root);
end

%% ─── LOAD SIMULINK DATA ─────────────────────────────────────────────────────
% Option A: From Simulink logged signals (replace with your variable names)
%   simOut = sim('your_model_name');
%   x       = simOut.logsout.get('x').Values.Data;
%   x_dot   = simOut.logsout.get('x_dot').Values.Data;
%   theta   = simOut.logsout.get('theta').Values.Data;
%   theta_dot = simOut.logsout.get('theta_dot').Values.Data;
%   u       = simOut.logsout.get('u').Values.Data;

% Option B: From workspace variables (if using "To Workspace" blocks)
%   signal = [x, x_dot, theta, theta_dot, u];

% Demo: Generate synthetic data for testing
fprintf('Using synthetic demo data (replace with Simulink output)\n\n');
N = 200;
t = linspace(0, 10, N)';
signal = [0.1*sin(t), 0.1*cos(t), 0.05*sin(2*t), 0.05*cos(2*t), round(rand(N,1))];


%% ─── RUN GAN ANOMALY DETECTION ─────────────────────────────────────────────
fprintf('Running anomaly detection on %d samples...\n', N);

py_signal = py.numpy.array(signal);
result = py.matlab_interface.detect_anomaly(py_signal);

scores = double(py.numpy.array(result{'anomaly_scores'}));
threshold = double(result{'threshold'});
is_faulty_cell = cell(result{'is_faulty'});
is_faulty = cellfun(@logical, is_faulty_cell);

fprintf('Results:\n');
fprintf('  Segments analysed: %d\n', length(scores));
fprintf('  Faulty segments:   %d\n', sum(is_faulty));
fprintf('  Mean score:        %.4f\n', double(result{'mean_score'}));


%% ─── VISUALISE ──────────────────────────────────────────────────────────────
figure('Name', 'Simulink Signal Analysis', 'Position', [50 50 1200 600]);

% Plot the original signals
subplot(2, 1, 1);
plot(t, signal(:, 1), 'b', t, signal(:, 3), 'r', 'LineWidth', 1.2);
xlabel('Time (s)');
ylabel('Amplitude');
title('Control Signals: x (blue) and \theta (red)');
legend('x (position)', '\theta (pole angle)');
grid on;

% Plot anomaly scores per segment
subplot(2, 1, 2);
bar(scores, 'FaceColor', [0.2 0.6 0.8]);
hold on;
yline(threshold, 'r--', sprintf('Threshold = %.1f', threshold), 'LineWidth', 2);
hold off;
xlabel('Segment Index');
ylabel('Anomaly Score');
title('GAN Anomaly Detection Scores');
grid on;

sgtitle('Simulink-GAN Integration Results', 'FontSize', 14);
