from collections import Counter
from torch.utils.data import Subset

classes = [
    "airplane", "automobile",
    "bird", "cat",
    "deer", "dog",
    "frog", "horse",
    "ship", "truck"
]

# Five sequential tasks (class-incremental split CIFAR-10)
tasks = [
    [0, 1],
    [2, 3],
    [4, 5],
    [6, 7],
    [8, 9]
]


def create_tasks(dataset, verbose=True):
    task_datasets = []

    for task_number, task_classes in enumerate(tasks):
        indices = [
            i for i, label in enumerate(dataset.targets)
            if label in task_classes
        ]
        task_datasets.append(Subset(dataset, indices))

        if verbose:
            counts = Counter(dataset.targets[i] for i in indices)
            print(f"\nTask {task_number + 1}")
            for class_id in task_classes:
                print(classes[class_id], counts[class_id])
            print("Total samples:", len(indices))

    return task_datasets


# Importing this module has no side effects; run it directly to inspect splits.
if __name__ == "__main__":
    from dataset import train_dataset, test_dataset

    train_tasks = create_tasks(train_dataset)
    test_tasks = create_tasks(test_dataset)
    print("\nNumber of training tasks:", len(train_tasks))
    print("Number of testing tasks:", len(test_tasks))
