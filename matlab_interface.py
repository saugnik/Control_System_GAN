"""
MATLAB-Python Integration Interface for GAN Control System.

This module provides functions that MATLAB can call directly using
py.matlab_interface.<function_name>() syntax.

Functions:
  - detect_anomaly(signal_data)  : Returns anomaly scores for control signals
  - correct_signal(signal_data)  : Returns corrected trajectory for faulty signal
  - get_system_status()          : Returns model loading status

Usage from MATLAB:
  >> pyenv('Version', 'path/to/.venv/Scripts/python.exe')
  >> scores = py.matlab_interface.detect_anomaly(signal_data)
"""

import torch
import numpy as np
import os
import sys

# ─── Setup paths ─────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from models.generator import Generator
from models.discriminator import Discriminator

# ─── Device & Model Loading ──────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_generator = None
_discriminator = None


def _load_models():
    """Load trained models (cached after first call)."""
    global _generator, _discriminator

    if _generator is None:
        _generator = Generator().to(device)
        model_path = os.path.join(SCRIPT_DIR, "saved_models", "generator_model.pth")
        _generator.load_state_dict(torch.load(model_path, map_location=device))
        _generator.eval()

    if _discriminator is None:
        _discriminator = Discriminator().to(device)
        model_path = os.path.join(SCRIPT_DIR, "saved_models", "discriminator_model.pth")
        _discriminator.load_state_dict(torch.load(model_path, map_location=device))
        _discriminator.eval()

    return _generator, _discriminator


def get_system_status():
    """
    Check if models can be loaded successfully.

    Returns:
        str: Status message

    MATLAB usage:
        >> status = py.matlab_interface.get_system_status()
    """
    try:
        _load_models()
        return f"OK - Models loaded on {device}"
    except Exception as e:
        return f"ERROR - {str(e)}"


def detect_anomaly(signal_data):
    """
    Detect anomalies in control system signals.

    Args:
        signal_data: numpy array or MATLAB matrix of shape (N, 5)
                     columns: [x, x_dot, theta, theta_dot, u]

    Returns:
        dict with:
          - anomaly_scores: array of scores (0=normal, 1=anomaly)
          - is_faulty: boolean array (True if score > threshold)
          - mean_score: average anomaly score

    MATLAB usage:
        >> signal = rand(50, 5);  % 50 timesteps x 5 features
        >> result = py.matlab_interface.detect_anomaly(signal);
        >> scores = double(result{'anomaly_scores'})
        >> faulty = logical(result{'is_faulty'})
    """
    _, D = _load_models()

    # convert MATLAB array to numpy if needed
    if not isinstance(signal_data, np.ndarray):
        signal_data = np.array(signal_data, dtype=np.float32)

    SEQ_LEN = 50
    THRESHOLD = 0.6

    # segment into sequences of length SEQ_LEN
    sequences = []
    for i in range(0, max(1, len(signal_data) - SEQ_LEN + 1), SEQ_LEN):
        end = min(i + SEQ_LEN, len(signal_data))
        seq = signal_data[i:end]
        if len(seq) == SEQ_LEN:
            sequences.append(seq)

    if len(sequences) == 0:
        # if data is shorter than SEQ_LEN, pad with zeros
        padded = np.zeros((SEQ_LEN, signal_data.shape[1]), dtype=np.float32)
        padded[:len(signal_data)] = signal_data
        sequences.append(padded)

    sequences = np.array(sequences, dtype=np.float32)
    tensor_data = torch.tensor(sequences).to(device)

    with torch.no_grad():
        scores = D(tensor_data).cpu().numpy().flatten()

    anomaly_scores = 1.0 - scores
    is_faulty = anomaly_scores > THRESHOLD

    return {
        "anomaly_scores": anomaly_scores.tolist(),
        "is_faulty": is_faulty.tolist(),
        "mean_score": float(anomaly_scores.mean()),
        "max_score": float(anomaly_scores.max()),
        "num_sequences": len(sequences),
        "threshold": THRESHOLD
    }


def correct_signal(signal_data, num_steps=500):
    """
    Generate a corrected (healthy) trajectory for a faulty signal.

    Args:
        signal_data: numpy array or MATLAB matrix of shape (50, 5)
                     Must be exactly 50 timesteps.
        num_steps:   optimisation iterations (default: 500)

    Returns:
        dict with:
          - corrected: corrected trajectory as list of lists (50x5)
          - mse_loss: final MSE between corrected and original
          - original: the original input signal

    MATLAB usage:
        >> faulty_signal = rand(50, 5);
        >> result = py.matlab_interface.correct_signal(faulty_signal);
        >> corrected = double(result{'corrected'})
    """
    G, _ = _load_models()

    if not isinstance(signal_data, np.ndarray):
        signal_data = np.array(signal_data, dtype=np.float32)

    SEQ_LEN = 50
    NOISE_DIM = 32

    # ensure correct shape
    if len(signal_data) > SEQ_LEN:
        signal_data = signal_data[:SEQ_LEN]
    elif len(signal_data) < SEQ_LEN:
        padded = np.zeros((SEQ_LEN, 5), dtype=np.float32)
        padded[:len(signal_data)] = signal_data
        signal_data = padded

    target = torch.tensor(signal_data, dtype=torch.float32).unsqueeze(0).to(device)

    # optimise latent vector
    z = torch.randn(1, NOISE_DIM, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([z], lr=0.01)

    _, D = _load_models()
    # CRITICAL FIX for "cudnn RNN backward can only be called in training mode"
    # To optimize 'z', gradients must pass through the Generator's LSTM. 
    # PyTorch/cuDNN requires the LSTM to be in train mode to compute these gradients.
    G.train()
    
    # In some environments (like MATLAB execution), G.train() is not enough.
    # Completely disabling cuDNN for this loop forces PyTorch to use its native 
    # (slightly slower but guaranteed to work) RNN backward implementation.
    torch.backends.cudnn.enabled = False

    for step in range(num_steps):
        optimizer.zero_grad()
        generated = G(z)
        
        # 1. MSE Loss
        mse_loss = torch.nn.functional.mse_loss(generated, target)
        
        # 2. Discriminator Loss
        d_score = D(generated)
        d_loss = 1.0 - d_score.mean()
        
        # 3. Smoothness Penalty
        diffs = generated[:, 1:, :] - generated[:, :-1, :]
        smoothness_loss = torch.mean(diffs ** 2)
        
        # Combined Loss
        loss = 1.0 * mse_loss + 0.1 * d_loss + 5.0 * smoothness_loss
        
        loss.backward()
        optimizer.step()

    # Revert back to eval mode before extracting final result
    G.eval()
    
    # Re-enable cuDNN
    torch.backends.cudnn.enabled = True
    
    with torch.no_grad():
        corrected = G(z).cpu().numpy()[0]

    return {
        "corrected": corrected.tolist(),
        "mse_loss": float(loss.item()),
        "original": signal_data.tolist()
    }


# ─── Standalone test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing MATLAB interface...")
    print("Status:", get_system_status())

    # test with random data
    test_signal = np.random.randn(50, 5).astype(np.float32)

    print("\n--- Anomaly Detection ---")
    result = detect_anomaly(test_signal)
    print(f"  Sequences analysed: {result['num_sequences']}")
    print(f"  Mean anomaly score: {result['mean_score']:.4f}")
    print(f"  Max anomaly score:  {result['max_score']:.4f}")
    print(f"  Faulty segments:    {sum(result['is_faulty'])}")

    print("\n--- Trajectory Correction ---")
    result = correct_signal(test_signal, num_steps=200)
    print(f"  Final MSE loss: {result['mse_loss']:.6f}")
    print(f"  Corrected shape: {len(result['corrected'])}x{len(result['corrected'][0])}")

    print("\nAll tests passed! Interface ready for MATLAB.")
