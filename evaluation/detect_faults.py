import torch
import numpy as np
from torch.utils.data import DataLoader

import sys
sys.path.append("../")

from models.discriminator import Discriminator
from utilities.dataset_loader import ControlDataset


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load trained discriminator
D = Discriminator().to(device)
D.load_state_dict(torch.load("../saved_models/discriminator_model.pth", map_location=device))
D.eval()


# Load fault dataset
fault_data = np.load("../dataset/fault_data.npy")


# Convert to sequences
SEQ_LEN = 50
sequences = []

for i in range(len(fault_data) - SEQ_LEN):
    sequences.append(fault_data[i:i+SEQ_LEN])

sequences = np.array(sequences)


dataset = ControlDataset("../dataset/normal_sequences.npy")
loader = DataLoader(dataset, batch_size=64, num_workers=0)


fault_sequences = torch.tensor(sequences, dtype=torch.float32)

scores = []

with torch.no_grad():

    for i in range(0, len(fault_sequences), 64):

        batch = fault_sequences[i:i+64].to(device)

        output = D(batch)

        scores.extend(output.cpu().numpy())


scores = np.array(scores)

anomaly_score = 1 - scores

np.save("../dataset/anomaly_scores.npy", anomaly_score)

threshold = 0.6

faults_detected = anomaly_score > threshold


print("Total samples:", len(anomaly_score))
print("Faults detected:", faults_detected.sum())