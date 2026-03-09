from torch.utils.data import DataLoader
from dataset_loader import ControlDataset

dataset = ControlDataset("../dataset/normal_sequences.npy")

loader = DataLoader(dataset, batch_size=64, shuffle=True)

for batch in loader:
    print(batch.shape)
    break