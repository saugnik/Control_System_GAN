clc;
clear;
close all;

%% Number of timesteps
T = 50;

% Time vector
t = linspace(0,5,T);

%% Generate a smooth "healthy" CartPole-like trajectory

% Cart position (small oscillation around center)
x = 0.2 * sin(0.8*t);

% Cart velocity (derivative-like behaviour)
x_dot = gradient(x);

% Pole angle (small oscillations near upright)
theta = 0.05 * sin(1.5*t);

% Angular velocity
theta_dot = gradient(theta);

% Control input (force applied to cart)
u = 0.5 * cos(0.8*t);

%% Inject a fault around timestep 25

fault_index = 25;

% Example fault 1: sensor noise in theta
theta(fault_index:end) = theta(fault_index:end) + 0.1*randn(1,length(theta(fault_index:end)));

% Example fault 2: sudden jump in velocity
x_dot(fault_index) = x_dot(fault_index) + 0.8;

%% Combine into a 50x5 matrix
% Columns: [x  x_dot  theta  theta_dot  u]

my_custom_signal = [x' x_dot' theta' theta_dot' u'];

%% Visualize the signals
figure;

subplot(5,1,1)
plot(x,'LineWidth',2)
title('Cart Position (x)')

subplot(5,1,2)
plot(x_dot,'LineWidth',2)
title('Cart Velocity (x\_dot)')

subplot(5,1,3)
plot(theta,'LineWidth',2)
title('Pole Angle (theta)')

subplot(5,1,4)
plot(theta_dot,'LineWidth',2)
title('Pole Angular Velocity (theta\_dot)')

subplot(5,1,5)
plot(u,'LineWidth',2)
title('Control Input (u)')
xlabel('Timestep')

%% Display matrix size
disp('Generated signal size:')
disp(size(my_custom_signal))

%% --------------------------------------------------------
% Passing the signal to your Python GAN correction function
% --------------------------------------------------------

% 1. VERY IMPORTANT: Tell MATLAB where your Python file lives
project_root = 'C:\Users\asaug\Documents\GAN_Control_System';
if count(py.sys.path, project_root) == 0
    insert(py.sys.path, int32(0), project_root);
end

% 2. Convert MATLAB matrix to NumPy array
py_signal = py.numpy.array(my_custom_signal);

% 3. First, let's detect anomalies to get the score:
anomaly_result = py.matlab_interface.detect_anomaly(py_signal);
anomaly_score = double(anomaly_result{'mean_score'});

disp('Anomaly score from GAN:')
disp(anomaly_score)

% 4. Call your Python function to correct the trajectory
% Notice the int32(500) - this tells it how many optimization steps to run
correction_result = py.matlab_interface.correct_signal(py_signal, int32(500));

% 5. Extract the corrected signal (Must pull it out of the Python list cell-by-cell)
corrected_cell = cell(correction_result{'corrected'});
corrected_signal = zeros(50, 5);
for i = 1:50
    row = double(py.numpy.array(corrected_cell{i}));
    corrected_signal(i, :) = row;
end

disp('Correction successful! Corrected matrix size:')
disp(size(corrected_signal))

%% Plot the difference for the first variable (Cart Position X)
figure;
plot(my_custom_signal(:, 1), 'r-', 'LineWidth', 2, 'DisplayName', 'Faulty Input');
hold on;
plot(corrected_signal(:, 1), 'g-', 'LineWidth', 2, 'DisplayName', 'GAN Corrected Output');
title('GAN Correction applied to Custom MATLAB Data');
legend;
grid on;
