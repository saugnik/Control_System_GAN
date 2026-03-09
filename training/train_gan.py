import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import sys
import os
import time
import matplotlib.pyplot as plt

sys.path.append("../")

from utilities.dataset_loader import ControlDataset
from models.generator import Generator
from models.discriminator import Discriminator



BATCH_SIZE = 64
EPOCHS = 50
NOISE_DIM = 32
LR = 0.0002


# choose device: use GPU if available, otherwise fall back to CPU
if torch.cuda.is_available():
    device = torch.device("cuda")
    print("Using GPU:", torch.cuda.get_device_name(0))
else:
    device = torch.device("cpu")
    print("CUDA not available, using CPU. Training will be slower.")



dataset = ControlDataset("../dataset/normal_sequences.npy")

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,  # use 0 on Windows to avoid multiprocessing issues
    pin_memory=True
)



G = Generator().to(device)
D = Discriminator().to(device)


optimizer_G = torch.optim.Adam(G.parameters(), lr=LR, betas=(0.5, 0.999))
optimizer_D = torch.optim.Adam(D.parameters(), lr=LR, betas=(0.5, 0.999))



criterion = nn.BCELoss()

# loss history for plotting
d_losses = []
g_losses = []

start_time = time.time()

for epoch in range(EPOCHS):

    epoch_d_loss = 0.0
    epoch_g_loss = 0.0
    num_batches = 0

    for real_seq in loader:

        real_seq = real_seq.to(device)

        batch_size = real_seq.size(0)

        real_labels = torch.ones(batch_size, 1, device=device)
        fake_labels = torch.zeros(batch_size, 1, device=device)



        optimizer_D.zero_grad()

        z = torch.randn(batch_size, NOISE_DIM, device=device)

        fake_seq = G(z)

        real_loss = criterion(D(real_seq), real_labels)
        fake_loss = criterion(D(fake_seq.detach()), fake_labels)

        d_loss = real_loss + fake_loss

        d_loss.backward()

        optimizer_D.step()



        optimizer_G.zero_grad()

        z = torch.randn(batch_size, NOISE_DIM, device=device)

        fake_seq = G(z)

        g_loss = criterion(D(fake_seq), real_labels)

        g_loss.backward()

        optimizer_G.step()

        epoch_d_loss += d_loss.item()
        epoch_g_loss += g_loss.item()
        num_batches += 1

    avg_d = epoch_d_loss / num_batches
    avg_g = epoch_g_loss / num_batches
    d_losses.append(avg_d)
    g_losses.append(avg_g)

    elapsed = time.time() - start_time
    print(f"Epoch {epoch+1}/{EPOCHS} | D Loss: {avg_d:.4f} | G Loss: {avg_g:.4f} | Time: {elapsed:.1f}s")



os.makedirs("../saved_models", exist_ok=True)

torch.save(G.state_dict(), "../saved_models/generator_model.pth")
torch.save(D.state_dict(), "../saved_models/discriminator_model.pth")

# save training loss plot
plt.figure(figsize=(10, 5))
plt.plot(d_losses, label="Discriminator Loss", color="#e74c3c")
plt.plot(g_losses, label="Generator Loss", color="#2ecc71")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("GAN Training Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("../saved_models/training_loss.png", dpi=150)
print(f"\nTraining finished in {time.time() - start_time:.1f}s. Models and loss plot saved.")
