%% GAN Control System - MATLAB Integration
% This script demonstrates how to call the GAN-based anomaly detection
% and trajectory correction system from MATLAB.
%
% Prerequisites:
%   1. Python 3.8+ with PyTorch, NumPy installed
%   2. Trained GAN models in saved_models/ folder
%   3. MATLAB R2021b or later (for pyrunfile/pyenv support)
%
% Setup:
%   Set the Python environment to your virtual environment:
%   >> pyenv('Version', 'C:\Users\asaug\Documents\GAN_Control_System\.venv\Scripts\python.exe')

%% ─── SETUP ──────────────────────────────────────────────────────────────────
clear; clc;

% Set project root (update this path if needed)
project_root = 'C:\Users\asaug\Documents\GAN_Control_System';

% Configure Python environment
try
    pe = pyenv('Version', fullfile(project_root, '.venv', 'Scripts', 'python.exe'));
    fprintf('Python %s configured at: %s\n', char(pe.Version), char(pe.Executable));
catch ME
    warning('Could not set Python environment: %s', ME.message);
    fprintf('Current Python: %s\n', char(pyenv().Version));
end

% Add project root to Python path
if count(py.sys.path, project_root) == 0
    insert(py.sys.path, int32(0), project_root);
end

% Check system status
status = char(py.matlab_interface.get_system_status());
fprintf('GAN System Status: %s\n\n', status);


%% ─── EXAMPLE 1: Anomaly Detection on Simulink/Control Signals ───────────────
fprintf('=== ANOMALY DETECTION ===\n');

% Generate example control signal (replace with your actual data)
% Columns: [x, x_dot, theta, theta_dot, u]
t = linspace(0, 5, 100)';  % 100 timesteps
x       = 0.1 * sin(2*pi*0.5*t);           % cart position
x_dot   = 0.1 * 2*pi*0.5 * cos(2*pi*0.5*t); % cart velocity
theta   = 0.05 * sin(2*pi*1.0*t);          % pole angle
theta_dot = 0.05 * 2*pi*1.0 * cos(2*pi*1.0*t); % angular velocity
u       = round(rand(100, 1));              % control input (0 or 1)

signal = [x, x_dot, theta, theta_dot, u];

% Convert to Python-compatible format and detect anomalies
py_signal = py.numpy.array(signal);
result = py.matlab_interface.detect_anomaly(py_signal);

% Extract results
anomaly_scores = double(py.numpy.array(result{'anomaly_scores'}));
mean_score = double(result{'mean_score'});
max_score  = double(result{'max_score'});
num_seqs   = double(result{'num_sequences'});
threshold  = double(result{'threshold'});

fprintf('  Sequences analysed: %d\n', num_seqs);
fprintf('  Mean anomaly score: %.4f\n', mean_score);
fprintf('  Max anomaly score:  %.4f\n', max_score);
fprintf('  Threshold:          %.2f\n', threshold);

if mean_score > threshold
    fprintf('  ⚠ ANOMALY DETECTED — System may be faulty!\n\n');
else
    fprintf('  ✓ System operating normally.\n\n');
end


%% ─── EXAMPLE 2: Trajectory Correction ───────────────────────────────────────
fprintf('=== TRAJECTORY CORRECTION ===\n');

% Take first 50 timesteps as the faulty signal
faulty_signal = signal(1:50, :);

% Add artificial fault (sensor noise) for demonstration
faulty_signal(:, 3) = faulty_signal(:, 3) + 0.3 * randn(50, 1);  % noisy theta

% Get corrected trajectory from GAN
py_faulty = py.numpy.array(faulty_signal);
correction_result = py.matlab_interface.correct_signal(py_faulty, int32(500));

% Extract corrected trajectory
corrected_cell = cell(correction_result{'corrected'});
corrected = zeros(50, 5);
for i = 1:50
    row = double(py.numpy.array(corrected_cell{i}));
    corrected(i, :) = row;
end

mse_loss = double(correction_result{'mse_loss'});
fprintf('  Correction MSE loss: %.6f\n\n', mse_loss);


%% ─── PLOT RESULTS ───────────────────────────────────────────────────────────
labels = {'x (position)', 'x\_dot (velocity)', '\theta (pole angle)', ...
          '\theta\_dot (angular vel)', 'u (control input)'};

figure('Name', 'GAN Trajectory Correction', 'NumberTitle', 'off', ...
       'Position', [100 100 1000 700]);

for i = 1:5
    subplot(3, 2, i);
    plot(faulty_signal(:, i), 'r-', 'LineWidth', 1.5, 'DisplayName', 'Faulty');
    hold on;
    plot(corrected(:, i), 'g-', 'LineWidth', 1.5, 'DisplayName', 'Corrected');
    hold off;
    title(labels{i});
    xlabel('Time step');
    legend('Location', 'best');
    grid on;
end

subplot(3, 2, 6);
bar(anomaly_scores);
title('Anomaly Scores per Segment');
xlabel('Segment');
ylabel('Anomaly Score');
yline(threshold, 'r--', 'Threshold', 'LineWidth', 1.5);
grid on;

sgtitle('GAN Control System — MATLAB Integration Results', 'FontSize', 14);


%% ─── EXAMPLE 3: Real-Time Monitoring Loop (Template) ────────────────────────
% Uncomment and adapt this for continuous monitoring of a Simulink model
%
% fprintf('=== REAL-TIME MONITORING ===\n');
% buffer = [];  % signal buffer
% SEQ_LEN = 50;
%
% for step = 1:1000
%     % --- Get new data point from Simulink or hardware ---
%     % new_sample = [x, x_dot, theta, theta_dot, u];  % from your system
%     new_sample = randn(1, 5);  % placeholder
%
%     buffer = [buffer; new_sample];
%
%     % When we have enough data, run detection
%     if size(buffer, 1) >= SEQ_LEN
%         window = buffer(end-SEQ_LEN+1:end, :);
%         py_window = py.numpy.array(window);
%         result = py.matlab_interface.detect_anomaly(py_window);
%         score = double(result{'mean_score'});
%
%         if score > 0.6
%             fprintf('Step %d: ⚠ ANOMALY (score=%.3f)\n', step, score);
%
%             % Get corrected trajectory
%             correction = py.matlab_interface.correct_signal(py_window);
%             % Use corrected trajectory for control adjustment...
%         else
%             fprintf('Step %d: ✓ Normal (score=%.3f)\n', step, score);
%         end
%     end
% end
