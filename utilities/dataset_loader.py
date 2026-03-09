import torch
from torch.utils.data import Dataset
import numpy as np

class ControlDataset(Dataset):

    def __init__(self, file_path):
        self.data = np.load(file_path)
        self.data = torch.tensor(self.data, dtype=torch.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]