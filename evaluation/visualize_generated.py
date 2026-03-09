import torch
import matplotlib.pyplot as plt
import sys

sys.path.append("../")

from models.generator import Generator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

G = Generator().to(device)
G.load_state_dict(torch.load("../saved_models/generator_model.pth", map_location=device))
G.eval()

z = torch.randn(1,32).to(device)

generated = G(z).cpu().detach().numpy()[0]

plt.plot(generated[:,2])  # pole angle
plt.title("Generated Control Trajectory")
plt.xlabel("Time step")
plt.ylabel("Pole angle")
plt.show()