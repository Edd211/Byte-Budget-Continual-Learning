# memory_budget.py
# Single source of truth: byte accounting lives in continual_learning/der.py
from continual_learning.der import bytes_per_sample

NUM_CLASSES = 10

BYTE_BUDGETS = {
    "small": 32 * 1024,
    "medium": 64 * 1024,
    "large": 128 * 1024,
}

# What the buffers ACTUALLY store:
#   raw:    uint8 image + 1 B label + fp16 logits
#   latent: uint8 latent + fp16 scale + 1 B label + fp16 logits
FORMATS = {
    "raw uint8 image (3x32x32)": bytes_per_sample(NUM_CLASSES),
    "latent 8x8x8 uint8": bytes_per_sample(NUM_CLASSES, latent_shape=(8, 8, 8)),
    "latent 4x8x8 uint8": bytes_per_sample(NUM_CLASSES, latent_shape=(4, 8, 8)),
    "latent 2x8x8 uint8": bytes_per_sample(NUM_CLASSES, latent_shape=(2, 8, 8)),
}

raw_bytes = FORMATS["raw uint8 image (3x32x32)"]

print(f"{'Format':<28}{'B/sample':>10}{'vs raw':>9}", end="")
for name in BYTE_BUDGETS:
    print(f"{name:>10}", end="")
print()

for fmt, size in FORMATS.items():
    print(f"{fmt:<28}{size:>10}{raw_bytes / size:>8.1f}x", end="")
    for budget in BYTE_BUDGETS.values():
        print(f"{budget // size:>10}", end="")
    print()
