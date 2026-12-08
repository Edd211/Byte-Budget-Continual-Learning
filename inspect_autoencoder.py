import argparse

import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.autoencoder import Autoencoder
from continual_learning.der import LatentReplayBuffer

parser = argparse.ArgumentParser()
parser.add_argument("--latent-channels", type=int, default=8)
parser.add_argument("--ae-path", default="autoencoder.pth")
parser.add_argument("--out", default="reconstruction_results.png")
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

test_dataset = datasets.CIFAR10(
    root="./data", train=False, download=False,
    transform=transforms.ToTensor()
)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

model = Autoencoder(latent_channels=args.latent_channels).to(device)
model.load_state_dict(
    torch.load(args.ae_path, map_location=device, weights_only=True)
)
model.eval()

# Uses the real storage path (uint8 latent + fp16 scale) via the buffer
buffer = LatentReplayBuffer(1, model, device)

float_sse = quant_sse = 0.0

with torch.no_grad():
    for images, _ in test_loader:
        images = images.to(device)

        float_sse += ((model(images) - images) ** 2).sum().item()

        stored = buffer._pack(images)
        quant_sse += ((buffer._unpack(stored) - images) ** 2).sum().item()

n = len(test_dataset) * 3 * 32 * 32
print(f"Test MSE (float latent):      {float_sse / n:.6f}")
print(f"Test MSE (uint8 stored latent): {quant_sse / n:.6f}")

images, _ = next(iter(test_loader))
images = images[:8].to(device)

with torch.no_grad():
    reconstructed = buffer._unpack(buffer._pack(images))

fig, axes = plt.subplots(2, 8, figsize=(16, 4))
for i in range(8):
    axes[0, i].imshow(images[i].cpu().permute(1, 2, 0))
    axes[0, i].axis("off")
    axes[0, i].set_title("Original")

    axes[1, i].imshow(reconstructed[i].cpu().permute(1, 2, 0).clamp(0, 1))
    axes[1, i].axis("off")
    axes[1, i].set_title("Stored + decoded")

plt.tight_layout()
plt.savefig(args.out)
print("Saved", args.out)
