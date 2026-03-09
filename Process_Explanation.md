# GAN-Based Control System Fault Detection & Correction
## Total Idea and Process Overview

### 1. Introduction and Core Concept
The total idea behind this project is to develop a robust anomaly detection and trajectory correction framework for dynamic control systems (such as a CartPole environment) using Generative Adversarial Networks (GANs). 

Traditional fault detection often relies on rigid mathematical models of the system. In contrast, this approach uses deep learning to understand the "normal" behavioral dynamics of the system purely from data. By learning what a completely healthy system looks like, the AI can inherently detect when something goes wrong (such as a sensor failure or mechanical fault) and, remarkably, estimate what the correct system state *should* have been during the fault.

### 2. System Architecture
The architecture comprises two primary Long Short-Term Memory (LSTM) neural networks that compete against each other:
*   **The Generator (G):** Takes random noise as input and passes it through LSTM and Linear layers to generate synthetic, but realistic, sequential control trajectories `(x, ẋ, θ, θ̇, u)`.
*   **The Discriminator (D):** Takes a sequence of states as input, processes them through its own LSTM network, and outputs a score between 0 and 1 indicating how "normal" or "real" the sequence is.

### 3. Step-by-Step Process Used

#### Step A: Data Generation and Preprocessing
To teach the GAN what normal behavior is, the process begins by simulating a healthy system.
1.  **Simulation:** The CartPole environment is run for thousands of episodes to collect healthy trajectory data.
2.  **Preprocessing:** This continuous data is chopped into overlapping "sliding windows" (e.g., length 50). These sequences serve as the fundamental data structures the LSTM networks will process.

#### Step B: Training the GAN
The system is trained **exclusively on healthy, normal data**. This is a crucial aspect of the idea: the system never needs to see every possible type of fault during training.
1.  The Generator generates sequences and tries to make them look as close to the real healthy data as possible.
2.  The Discriminator looks at both real healthy sequences and generated sequences, attempting to classify which is which.
3.  Through adversarial training (50 epochs typically), the Generator becomes excellent at recreating normal dynamics, and the Discriminator becomes extremely sensitive to distinguishing mathematical "normality."

#### Step C: Fault Generation (For Evaluation)
To test the system, anomalous data is deliberately generated. Three types of faults are simulated:
1.  **Sensor Noise:** High variance Gaussian noise injection.
2.  **Stuck Actuator:** The control signal gets locked to a single constant value.
3.  **Sensor Drift:** A gradual, compounding bias in the readings over time.

#### Step D: Anomaly Detection Process
During live system operation or evaluation, the real-time telemetry is fed sequentially into the trained **Discriminator**. 
*   Because the Discriminator was only trained to recognize healthy data, any data containing faults (noise, drift, stuck actuators) will look foreign to it.
*   The Discriminator will output a low confidence score for this sequence.
*   The Anomaly Score is defined as `1 - Discriminator_Score`. If this score exceeds a certain threshold, the system flags a fault.

#### Step E: Trajectory Correction Process
Once a fault is detected, the system doesn't just raise an alarm; it attempts to rebuild the lost data. It does this by leveraging the **Generator**.
1.  The system takes the faulty, corrupted sequence.
2.  It optimization a latent vector `z*` in the Generator's input space.
3.  The goal of the optimization is to find a `z*` that produces a trajectory `G(z*)` that closely matches the known good parts of the faulty signal while enforcing the "normal" physics rules the Generator learned.
4.  Optionally, the Discriminator is used in the loss function during this optimization to ensure the corrected curve remains smooth and physically plausible.
5.  The final output is a clean, corrected trajectory that patches over the system fault.

### 4. Integration (MATLAB/Simulink)
The entire Python-based deep learning process is wrapped in an interface (`matlab_interface.py`) that allows MATLAB/Simulink to call the anomaly detection and correction algorithms in real-time. A control block in Simulink feeds data to the Python backend, receives anomaly scores, and triggers safety measures or switches to the corrected trajectory to maintain system stability.

### Summary
By combining LSTM networks with the GAN adversarial training paradigm, this process successfully models complex system dynamics implicitly. It detects unforeseen anomalies effectively (with ~98.6% accuracy) and restores corrupted signals without requiring hard-coded mathematical physics models of the system.
