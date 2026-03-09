import torch
from generator import Generator

G = Generator()

z = torch.randn(64, 32)

fake_data = G(z)

print("Generated shape:", fake_data.shape)