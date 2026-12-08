import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.autoencoder import Autoencoder

parser = argparse.ArgumentParser()
parser.add_argument("--latent-channels", type=int, default=8)
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--out", default="autoencoder.pth")
parser.add_argument("--classes", type=int, nargs="*", default=None,
                    help="train only on these classes, e.g. --classes 0 1 "
                         "(avoids seeing future tasks)")
parser.add_argument("--no-qat", action="store_true",
                    help="disable quantization-aware training")
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

train_dataset = datasets.CIFAR10(
    root="./data", train=True, download=True,
    transform=transforms.ToTensor()
)

if args.classes:
    idx = [i for i, y in enumerate(train_dataset.targets) if y in args.classes]
    train_dataset = Subset(train_dataset, idx)
    print("Training on classes:", args.classes, f"({len(idx)} images)")

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

model = Autoencoder(latent_channels=args.latent_channels).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


def fake_quant(z):
    """uint8 quantization with a straight-through gradient. Matches the
    per-sample max scaling used by LatentReplayBuffer, so the decoder learns
    to tolerate the exact error the replay buffer introduces."""
    scale = z.flatten(1).amax(dim=1).clamp_min(1e-4).view(-1, 1, 1, 1)
    q = torch.round(z / scale * 255).clamp(0, 255) / 255 * scale
    return z + (q - z).detach()


for epoch in range(args.epochs):

    model.train()
    total_loss = 0

    for images, _ in train_loader:
        images = images.to(device)

        z = model.encoder(images)
        if not args.no_qat:
            z = fake_quant(z)
        reconstructed = model.decoder(z)

        loss = criterion(reconstructed, images)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch [{epoch + 1}/{args.epochs}], "
          f"Loss: {total_loss / len(train_loader):.6f}")

torch.save(model.state_dict(), args.out)
print("Autoencoder training complete! Saved to", args.out)
