import torch
import torch.nn.functional as F

from continual_learning.der import DER, LatentReplayBuffer, bytes_per_sample
from models.classifier import CNNClassifier
from models.autoencoder import Autoencoder

device = "cpu"

images = torch.rand(8, 3, 32, 32)
labels = torch.randint(0, 10, (8,))


def smoke_test(der, name, expect_dtype):
    print(f"\n--- {name} ---")

    der.train_task([(images, labels)], epochs=2)
    der.train_task([(images, labels)], epochs=1)  

    print("Buffer capacity:", der.buffer.capacity)
    print("Stored samples:", len(der.buffer.images))

    stored = der.buffer.images[0]
    stored = stored[0] if isinstance(stored, tuple) else stored
    print("Stored item shape:", tuple(stored.shape), "dtype:", stored.dtype)
    assert stored.dtype == expect_dtype

    x, y, z = der.buffer.sample(4, device)
    print("Replay image shape:", tuple(x.shape))
    print("Replay logits shape:", tuple(z.shape))
    assert x.shape == (4, 3, 32, 32) and z.shape == (4, 10)
    assert 0.0 <= x.min().item() and x.max().item() <= 1.0


assert bytes_per_sample() == 3093
assert bytes_per_sample(latent_shape=(4, 8, 8)) == 279
assert bytes_per_sample(latent_shape=(4, 8, 8), bits=4,
                        int8_logits=True, with_nseen=True) == 144
print("Byte accounting checks passed.")

raw = DER(CNNClassifier(), buffer_capacity=20, alpha=1.0, beta=0.5,
          learning_rate=0.001, device=device)
smoke_test(raw, "raw buffer", torch.uint8)

# latent buffer 
buf = LatentReplayBuffer(20, Autoencoder(latent_channels=8), device)
latent = DER(CNNClassifier(), buffer=buf, alpha=1.0, beta=0.5,
             learning_rate=0.001, device=device,
             ace=True, recon_prob=0.5, cosine=True)
smoke_test(latent, "latent buffer", torch.uint8)

# ACE masking
logits = torch.randn(6, 10)
y = torch.tensor([0, 1, 0, 1, 0, 1])
expected = F.cross_entropy(logits[:, :2], y)
assert torch.allclose(latent._new_data_loss(logits, y), expected, atol=1e-5)
print("\nACE masking check passed.")

mixed = latent._mix_reconstructions(images.to(device))
assert mixed.shape == images.shape and 0.0 <= mixed.min() and mixed.max() <= 1.0
print("Reconstruction mixing check passed.")

# DER-L: 4-bit latents, int8 logits, first-epoch insert, refresh, mask
imgs_a, y_a = torch.rand(8, 3, 32, 32), torch.randint(0, 5, (8,))
imgs_b, y_b = torch.rand(8, 3, 32, 32), torch.randint(5, 10, (8,))

buf4 = LatentReplayBuffer(16, Autoencoder(latent_channels=4), device,
                          bits=4, int8_logits=True)
derl = DER(CNNClassifier(), buffer=buf4, alpha=1.0, beta=1.0, device=device,
           recon_prob=0.5, dark_mask=True, refresh=True, insert_first=True)

derl.train_task([(imgs_a, y_a)], epochs=2, task_classes=[0, 1, 2, 3, 4])
derl.train_task([(imgs_b, y_b)], epochs=2, task_classes=[5, 6, 7, 8, 9])

assert derl.n_seen == 10
assert set(buf4.nseen) <= {5, 10}
packed = buf4.images[0][0]
assert packed.shape == (128,) and packed.dtype == torch.uint8   # 256 nibbles
q, scale = buf4.logits[0]
assert q.dtype == torch.int8 and scale.dtype == torch.float16
x, y, z = buf4.sample(4, device)
assert x.shape == (4, 3, 32, 32) and z.shape == (4, 10)
print("4-bit packing / int8 logits / refresh checks passed.")

xs = torch.rand(4, 3, 32, 32).to(device)
zref = buf4.ae.encoder(xs)
st = buf4._pack(xs)
pk = torch.stack([s[0] for s in st]).to(device)
q4 = torch.stack([(pk >> 4) & 15, pk & 15], dim=2).reshape(-1, *buf4.latent_shape).float()
sc = torch.stack([s[1] for s in st]).to(device).float().view(-1, 1, 1, 1)
assert (q4 / 15 * sc - zref).abs().max() <= sc.max() / 15 + 1e-6
print("Nibble round-trip check passed.")

derl.n_seen = 10
val = derl._dark_loss(torch.zeros(2, 10), torch.ones(2, 10), torch.tensor([4, 10]))
assert abs(val.item() - 1.0) < 1e-6
print("Dark-mask loss check passed.")

print("\nAll DER smoke tests passed.")
