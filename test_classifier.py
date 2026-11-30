
import torch
from models.classifier import CNNClassifier

model = CNNClassifier()

images = torch.rand(64, 3, 32, 32)
outputs = model(images)

print("Input shape:", images.shape)
print("Output shape:", outputs.shape)
print("Number of parameters:", sum(p.numel() for p in model.parameters()))
