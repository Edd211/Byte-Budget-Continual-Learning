
import torch

from continual_learning.der import DER
from models.classifier import CNNClassifier


device = "cuda" if torch.cuda.is_available() else "cpu"

model = CNNClassifier()

der = DER(
    model=model,
    buffer_capacity=20,
    alpha=0.5,
    learning_rate=0.001,
    device=device
)

# Generate sample images and labels
images = torch.rand(8, 3, 32, 32)
labels = torch.randint(0, 10, (8,))

# Generate model predictions
with torch.no_grad():
    logits = model(images)

# Add samples to replay buffer
der.buffer.add_batch(images, labels, logits)

print("Buffer capacity:", der.buffer.capacity)
print("Stored samples:", len(der.buffer.images))
print("Stored image shape:", der.buffer.images[0].shape)
print("Stored image data type:", der.buffer.images[0].dtype)

# Test replay sampling
replay = der.buffer.sample(4, device)

print("Replay image shape:", replay[0].shape)
print("Replay logits shape:", replay[2].shape)

# Test a training step using replay
der.train_task(
    [(images, labels)],
    epochs=1
)
