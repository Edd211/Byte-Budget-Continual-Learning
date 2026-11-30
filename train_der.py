
import torch
from torch.utils.data import DataLoader

from dataset import train_dataset, test_dataset
from tasks import tasks
from models.classifier import CNNClassifier
from continual_learning.der import DER
from torch.utils.data import Subset


device = "cuda" if torch.cuda.is_available() else "cpu"

BYTE_BUDGET = 64 * 1024  # 64 KiB
SAMPLE_BYTES = 3113
BUFFER_CAPACITY = BYTE_BUDGET // SAMPLE_BYTES

EPOCHS_PER_TASK = 3
BATCH_SIZE = 64

print("Device:", device)
print("Byte budget:", BYTE_BUDGET)
print("Buffer capacity:", BUFFER_CAPACITY)


# Create model and DER
model = CNNClassifier()

der = DER(
    model=model,
    buffer_capacity=BUFFER_CAPACITY,
    alpha=0.5,
    learning_rate=0.001,
    device=device
)

test_loaders = []

for task_classes in tasks:

    indices = [
        i for i, label in enumerate(test_dataset.targets)
        if label in task_classes
    ]

    subset = Subset(test_dataset, indices)

    loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loaders.append(loader)


def evaluate(model, loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100 * correct / total


# Store accuracy after each task
results = []


# Sequential training
for task_index, task_classes in enumerate(tasks):

    print(f"\n========== TASK {task_index + 1} ==========")
    print("Classes:", task_classes)

    train_indices = [
        i for i, label in enumerate(train_dataset.targets)
        if label in task_classes
    ]

    train_subset = Subset(train_dataset, train_indices)

    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    der.train_task(
        train_loader,
        epochs=EPOCHS_PER_TASK
    )

    task_accuracies = []

    for previous_task in range(task_index + 1):

        accuracy = evaluate(
            der.model,
            test_loaders[previous_task]
        )

        task_accuracies.append(accuracy)

        print(
            f"Task {previous_task + 1} accuracy: "
            f"{accuracy:.2f}%"
        )

    results.append(task_accuracies)


# Save results
with open("der_results.txt", "w") as file:

    for task_index, accuracies in enumerate(results):

        file.write(f"After task {task_index + 1}:\n")

        for previous_task, accuracy in enumerate(accuracies):

            file.write(
                f"Task {previous_task + 1}: "
                f"{accuracy:.2f}%\n"
            )

torch.save(
    der.model.state_dict(),
    "der_classifier.pth"
)

print("\nDER training complete.")
print("Results saved to der_results.txt")
print("Model saved to der_classifier.pth")
