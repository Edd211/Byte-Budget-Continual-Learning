import torch
from models.classifier import CNNClassifier

images = torch.rand(64, 3, 32, 32)

for bn in (False, True):
    model = CNNClassifier(batch_norm=bn)
    outputs = model(images)
    print(f"batch_norm={bn}")
    print("  Input shape:", tuple(images.shape))
    print("  Output shape:", tuple(outputs.shape))
    print("  Parameters:", sum(p.numel() for p in model.parameters()))

# Old checkpoints must still load into the default model
old_keys = {
    "features.0.weight", "features.0.bias", "features.3.weight",
    "features.3.bias", "features.6.weight", "features.6.bias",
    "classifier.1.weight", "classifier.1.bias",
    "classifier.3.weight", "classifier.3.bias",
}
assert set(CNNClassifier().state_dict().keys()) == old_keys
print("\nDefault layout matches the original checkpoints.")
