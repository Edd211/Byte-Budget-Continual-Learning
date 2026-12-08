import argparse
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dataset import train_dataset, test_dataset
from tasks import tasks
from models.classifier import CNNClassifier
from models.autoencoder import Autoencoder
from continual_learning.der import (
    DER, ReplayBuffer, LatentReplayBuffer, bytes_per_sample
)

parser = argparse.ArgumentParser()
parser.add_argument("--buffer", choices=["none", "raw", "latent"], default="latent")
parser.add_argument("--budget-kib", type=int, default=64)
parser.add_argument("--latent-channels", type=int, default=8)
parser.add_argument("--bits", type=int, choices=[4, 8], default=8,
                    help="latent quantization bits (AE should be trained with "
                         "the same --bits)")
parser.add_argument("--ae-path", default="autoencoder.pth")
parser.add_argument("--alpha", type=float, default=0.3)
parser.add_argument("--beta", type=float, default=1.0)
parser.add_argument("--no-ace", action="store_true")
parser.add_argument("--no-cosine", action="store_true")
parser.add_argument("--recon-prob", type=float, default=0.5)
parser.add_argument("--bn", action="store_true")
# --- DER-L components ---
parser.add_argument("--insert-first", action="store_true",
                    help="store samples in the first epoch of each task")
parser.add_argument("--refresh", action="store_true",
                    help="recompute stored logits at end of task (final model, "
                         "on the stored reconstruction)")
parser.add_argument("--dark-mask", action="store_true",
                    help="logit-MSE only on old-task samples and seen classes")
parser.add_argument("--int8-logits", action="store_true",
                    help="store logits as int8 + fp16 scale (latent buffer)")
parser.add_argument("--der-l", action="store_true",
                    help="all four DER-L components at once")
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--name", default=None)
args = parser.parse_args()

if args.der_l:
    args.insert_first = args.refresh = args.dark_mask = args.int8_logits = True

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

device = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 64
BYTE_BUDGET = args.budget_kib * 1024
with_nseen = args.dark_mask or args.refresh   # costs 1 B/sample

# ---- buffer sized from the exact bytes stored per sample ----
if args.buffer == "none":
    per_sample = 0
    buffer = ReplayBuffer(0)
elif args.buffer == "raw":
    per_sample = bytes_per_sample(with_nseen=with_nseen)
    buffer = ReplayBuffer(BYTE_BUDGET // per_sample)
else:
    latent_shape = (args.latent_channels, 8, 8)
    per_sample = bytes_per_sample(
        latent_shape=latent_shape, bits=args.bits,
        int8_logits=args.int8_logits, with_nseen=with_nseen,
    )

    ae = Autoencoder(latent_channels=args.latent_channels)
    ae.load_state_dict(
        torch.load(args.ae_path, map_location=device, weights_only=True)
    )
    buffer = LatentReplayBuffer(
        BYTE_BUDGET // per_sample, ae, device,
        bits=args.bits, int8_logits=args.int8_logits,
    )

print(f"Device: {device} | buffer: {args.buffer} | "
      f"{per_sample} B/sample | capacity: {buffer.capacity}")

der = DER(
    model=CNNClassifier(batch_norm=args.bn),
    buffer=buffer,
    alpha=args.alpha,
    beta=args.beta,
    learning_rate=0.001,
    device=device,
    ace=not args.no_ace,
    recon_prob=args.recon_prob,
    cosine=not args.no_cosine,
    dark_mask=args.dark_mask,
    refresh=args.refresh,
    insert_first=args.insert_first,
)


def task_indices(dataset, classes):
    return np.where(np.isin(dataset.targets, classes))[0].tolist()


test_loaders = [
    DataLoader(Subset(test_dataset, task_indices(test_dataset, c)),
               batch_size=BATCH_SIZE, shuffle=False)
    for c in tasks
]


def evaluate(model, loader):
    model.eval()
    correct = total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    model.train()
    return 100 * correct / total


results = []  # results[t][j] = accuracy on task j after training task t

for t, task_classes in enumerate(tasks):
    print(f"\n========== TASK {t + 1} | classes {task_classes} ==========")

    train_loader = DataLoader(
        Subset(train_dataset, task_indices(train_dataset, task_classes)),
        batch_size=BATCH_SIZE, shuffle=True,
    )

    der.train_task(train_loader, epochs=args.epochs, task_classes=task_classes)

    accs = [evaluate(der.model, test_loaders[j]) for j in range(t + 1)]
    results.append(accs)

    for j, a in enumerate(accs):
        print(f"Task {j + 1} accuracy: {a:.2f}%")

final = results[-1]
avg_acc = sum(final) / len(final)
forgetting = [
    max(results[t][j] for t in range(j, len(results))) - final[j]
    for j in range(len(final) - 1)
]
avg_forgetting = sum(forgetting) / len(forgetting)

print(f"\nFinal average accuracy: {avg_acc:.2f}%")
print(f"Average forgetting:     {avg_forgetting:.2f}%")

tag = f"{args.name or args.buffer}_seed{args.seed}"
with open(f"der_results_{tag}.txt", "w") as f:
    for t, accs in enumerate(results):
        f.write(f"After task {t + 1}:\n")
        for j, a in enumerate(accs):
            f.write(f"Task {j + 1}: {a:.2f}%\n")
    f.write(f"\nFinal average accuracy: {avg_acc:.2f}%\n")
    f.write(f"Average forgetting: {avg_forgetting:.2f}%\n")
    f.write(f"Buffer capacity: {buffer.capacity} ({per_sample} B/sample)\n")
    f.write(f"Config: {vars(args)}\n")

torch.save(der.model.state_dict(), f"der_classifier_{tag}.pth")
print(f"Saved der_results_{tag}.txt and der_classifier_{tag}.pth")
