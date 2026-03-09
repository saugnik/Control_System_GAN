import numpy as np
import os

SEQ_LEN = 50

data = np.load("../dataset/normal_data.npy")

sequences = []

for i in range(len(data) - SEQ_LEN):
    seq = data[i:i+SEQ_LEN]
    sequences.append(seq)

sequences = np.array(sequences)

os.makedirs("../dataset", exist_ok=True)

np.save("../dataset/normal_sequences.npy", sequences)

print("Sequence dataset shape:", sequences.shape)