import torch
from collections import Counter
from continual_learning.der import ReplayBuffer

CAPACITY = 100
SAMPLES_PER_CLASS = 500
tasks = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]

buffer = ReplayBuffer(capacity=CAPACITY)

for t, classes in enumerate(tasks):

    # Interleave the task's classes in batches, like a real stream
    labels_all = torch.tensor(classes).repeat_interleave(SAMPLES_PER_CLASS)
    labels_all = labels_all[torch.randperm(len(labels_all))]

    for start in range(0, len(labels_all), 50):
        labels = labels_all[start:start + 50]
        images = torch.rand(len(labels), 3, 32, 32)
        logits = torch.rand(len(labels), 10)
        buffer.add_batch(images, labels, logits)

    counts = Counter(int(l) for l in buffer.labels)
    print(f"After task {t + 1}: {dict(sorted(counts.items()))}")

    assert len(buffer.images) == CAPACITY
    assert max(counts.values()) - min(counts.values()) <= 1, "buffer not balanced"
    assert set(counts) == {c for task in tasks[:t + 1] for c in task}

assert buffer.images[0].dtype == torch.uint8
assert buffer.logits[0].dtype == torch.float16
print("\nBalanced buffer test passed.")
