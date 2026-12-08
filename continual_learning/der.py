import random
from collections import Counter
from math import ceil, prod

import torch
import torch.nn as nn
import torch.nn.functional as F


def bytes_per_sample(
    num_classes=10,
    image_shape=(3, 32, 32),
    latent_shape=None,
    bits=8,
    int8_logits=False,
    with_nseen=False,
):
    """Exact bytes stored per replay sample.

    payload : raw uint8 image, or packed latent (bits/value) + fp16 scale
    label   : 1 B
    logits  : fp16 (2 B/class) or int8 (1 B/class) + fp16 scale
    n_seen  : 1 B, only when the dark-knowledge mask / refresh needs it
    Defaults reproduce the earlier formats (raw 3093 B, latent 4x8x8 279 B).
    """
    if latent_shape:
        payload = ceil(prod(latent_shape) * bits / 8) + 2
    else:
        payload = prod(image_shape)

    logits = (num_classes + 2) if int8_logits else 2 * num_classes
    return payload + 1 + logits + (1 if with_nseen else 0)


def augment(x, pad=4):
    """Random crop (reflect padded) + horizontal flip for a batch, any device."""
    b, _, h, w = x.shape
    flip = torch.rand(b, device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    ys = torch.randint(0, 2 * pad + 1, (b,)).tolist()
    xs = torch.randint(0, 2 * pad + 1, (b,)).tolist()
    return torch.stack(
        [xp[k, :, ys[k]:ys[k] + h, xs[k]:xs[k] + w] for k in range(b)]
    )


class ReplayBuffer:
    """Class-balanced reservoir buffer: raw uint8 images + fp16 logits.

    Subclasses change the storage format by overriding the _pack/_unpack hooks.
    `nseen[i]` = number of classes seen when sample i's logits were stored.
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.images = []
        self.labels = []
        self.logits = []
        self.nseen = []
        self.class_seen = Counter()

    # ---- storage format hooks ----
    def _pack(self, images):
        q = images.detach().cpu().mul(255).round().clamp(0, 255).to(torch.uint8)
        return list(q)

    def _unpack(self, stored):
        return torch.stack(stored).float() / 255.0

    def _pack_logits(self, z):
        return z.half()

    def _unpack_logits(self, stored):
        return torch.stack(stored).float()

    # ---- class-balanced reservoir ----
    def _slot(self, c):
        """-1 = append, i = overwrite slot i, None = discard sample."""
        if self.capacity == 0:
            return None

        self.class_seen[c] += 1

        if len(self.images) < self.capacity:
            return -1

        counts = Counter(int(l) for l in self.labels)
        largest = max(counts, key=counts.get)

        if counts[c] < counts[largest]:
            pool = [i for i, l in enumerate(self.labels) if int(l) == largest]
            return random.choice(pool)

        pool = [i for i, l in enumerate(self.labels) if int(l) == c]
        j = random.randrange(self.class_seen[c])
        return pool[j] if j < len(pool) else None

    def add_batch(self, images, labels, logits, n_seen=None):
        packed = self._pack(images)
        ns = 0 if n_seen is None else int(n_seen)

        for item, label, logit in zip(packed, labels, logits):
            slot = self._slot(int(label))
            if slot is None:
                continue

            label = label.detach().cpu().to(torch.uint8)
            logit = self._pack_logits(logit.detach().cpu().float())

            if slot == -1:
                self.images.append(item)
                self.labels.append(label)
                self.logits.append(logit)
                self.nseen.append(ns)
            else:
                self.images[slot] = item
                self.labels[slot] = label
                self.logits[slot] = logit
                self.nseen[slot] = ns

    def sample(self, batch_size, device, with_meta=False):
        if len(self.images) == 0:
            return None

        count = min(batch_size, len(self.images))
        idx = random.sample(range(len(self.images)), count)

        images = self._unpack([self.images[i] for i in idx]).to(device)
        labels = torch.stack([self.labels[i] for i in idx]).long().to(device)
        logits = self._unpack_logits([self.logits[i] for i in idx]).to(device)

        if with_meta:
            ns = torch.tensor([self.nseen[i] for i in idx], device=device)
            return images, labels, logits, ns
        return images, labels, logits

    @torch.no_grad()
    def refresh_logits(self, model, device, n_seen, batch=256):
        """Recompute stored logits of samples inserted during the current task
        with the *final* task model, on the stored (reconstructed) input.
        Early-epoch logits are immature and were computed on a different input."""
        idx = [i for i, ns in enumerate(self.nseen) if ns == n_seen]
        if not idx:
            return 0

        was_training = model.training
        model.eval()

        for s in range(0, len(idx), batch):
            chunk = idx[s:s + batch]
            x = self._unpack([self.images[i] for i in chunk]).to(device)
            out = model(x).cpu().float()
            for i, z in zip(chunk, out):
                self.logits[i] = self._pack_logits(z)

        model.train(was_training)
        return len(idx)


class LatentReplayBuffer(ReplayBuffer):
    """Stores the autoencoder latent quantized to 8 or 4 bits (+ fp16 scale).

    The encoder ends in ReLU, so latents are >= 0 and one scale (the max) per
    sample is enough. 4-bit values are packed two per byte. Optionally the
    logits are stored as int8 + fp16 scale. Replay images are decoded on the
    fly by the frozen autoencoder.
    """

    def __init__(self, capacity, autoencoder, device="cpu",
                 bits=8, int8_logits=False):
        super().__init__(capacity)
        assert bits in (4, 8)

        self.device = torch.device(device)
        self.bits = bits
        self.levels = 2 ** bits - 1
        self.int8_logits = int8_logits

        self.ae = autoencoder.to(self.device).eval()
        for p in self.ae.parameters():
            p.requires_grad_(False)

        with torch.no_grad():
            dummy = torch.zeros(1, 3, 32, 32, device=self.device)
            self.latent_shape = tuple(self.ae.encoder(dummy).shape[1:])

        if bits == 4:
            assert prod(self.latent_shape) % 2 == 0

    @torch.no_grad()
    def _pack(self, images):
        z = self.ae.encoder(images.to(self.device))
        scale = z.flatten(1).amax(dim=1).clamp_min(1e-4).half()
        q = z / scale.float().view(-1, 1, 1, 1) * self.levels
        q = q.round().clamp(0, self.levels).to(torch.uint8).cpu()

        if self.bits == 4:
            flat = q.flatten(1)
            q = (flat[:, 0::2] << 4) | flat[:, 1::2]

        return list(zip(q, scale.cpu()))

    @torch.no_grad()
    def _unpack(self, stored):
        packed = torch.stack([s[0] for s in stored]).to(self.device)
        scale = torch.stack([s[1] for s in stored]).to(self.device).float()

        if self.bits == 4:
            hi = (packed >> 4) & 0x0F
            lo = packed & 0x0F
            q = torch.stack([hi, lo], dim=2).reshape(
                -1, *self.latent_shape
            )
        else:
            q = packed

        z = q.float() / self.levels * scale.view(-1, 1, 1, 1)
        return self.ae.decoder(z)

    @torch.no_grad()
    def reconstruct(self, images):
        """Exact storage round trip (encode -> quantize -> decode)."""
        return self._unpack(self._pack(images))

    def _pack_logits(self, z):
        if not self.int8_logits:
            return z.half()
        scale = z.abs().max().clamp_min(1e-4).half()
        q = (z / scale.float() * 127).round().clamp(-127, 127).to(torch.int8)
        return (q, scale)

    def _unpack_logits(self, stored):
        if not self.int8_logits:
            return torch.stack(stored).float()
        q = torch.stack([s[0] for s in stored]).float()
        scale = torch.stack([s[1] for s in stored]).float()
        return q / 127.0 * scale.view(-1, 1)


class DER:
    """DER++ with optional forgetting reducers (all switchable).

    ace          ER-ACE: new-data CE only over classes present in the batch.
    recon_prob   share of new images replaced by their AE reconstruction.
    cosine       LR restarts each task and decays with a cosine.
    insert_first store samples during the FIRST epoch (so current-task samples
                 are in the buffer for the rest of the task, which ACE needs)
                 instead of the last epoch.
    refresh      at the end of a task, recompute the stored logits of the
                 samples inserted in that task with the final model, on their
                 stored reconstruction.
    dark_mask    logit-MSE only on samples from *earlier* tasks and only on the
                 classes that existed when the logits were stored (future-class
                 and current-class logits are left to the replay CE).
    """

    def __init__(
        self,
        model,
        buffer_capacity=0,
        alpha=0.3,
        beta=1.0,
        learning_rate=0.001,
        device="cpu",
        buffer=None,
        use_augmentation=True,
        ace=True,
        recon_prob=0.0,
        cosine=True,
        dark_mask=False,
        refresh=False,
        insert_first=False,
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)

        self.buffer = buffer if buffer is not None else ReplayBuffer(buffer_capacity)

        self.alpha = alpha
        self.beta = beta
        self.use_augmentation = use_augmentation
        self.ace = ace
        self.recon_prob = recon_prob
        self.cosine = cosine
        self.dark_mask = dark_mask
        self.refresh = refresh
        self.insert_first = insert_first
        self.base_lr = learning_rate
        self.n_seen = 0          # classes seen so far (tasks use ordered class ids)
        self.criterion = nn.CrossEntropyLoss()

        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=learning_rate
        )

    def _aug(self, x):
        return augment(x) if self.use_augmentation else x

    def _new_data_loss(self, outputs, labels):
        if not self.ace:
            return self.criterion(outputs, labels)

        present = torch.zeros(
            outputs.size(1), dtype=torch.bool, device=outputs.device
        )
        present[labels.unique()] = True
        masked = outputs.masked_fill(~present, -1e9)
        return self.criterion(masked, labels)

    def _dark_loss(self, out, stored, ns):
        if not self.dark_mask:
            return F.mse_loss(out, stored)

        dims = torch.arange(out.size(1), device=out.device).view(1, -1)
        ns = ns.to(out.device).view(-1, 1)
        valid = ((dims < ns) & (ns < self.n_seen)).float()
        return (((out - stored) ** 2) * valid).sum() / valid.sum().clamp_min(1.0)

    def _mix_reconstructions(self, images):
        if self.recon_prob <= 0 or not hasattr(self.buffer, "reconstruct"):
            return images

        mask = torch.rand(images.size(0), device=images.device) < self.recon_prob
        if not mask.any():
            return images

        mixed = images.clone()
        mixed[mask] = self.buffer.reconstruct(images[mask]).to(images.device)
        return mixed

    def train_task(self, train_loader, epochs=1, task_classes=None):
        self.model.train()

        if task_classes is not None:
            self.n_seen = max(self.n_seen, max(task_classes) + 1)

        for group in self.optimizer.param_groups:
            group["lr"] = self.base_lr

        scheduler = None
        if self.cosine:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=max(epochs * len(train_loader), 1),
                eta_min=self.base_lr * 0.05,
            )

        for epoch in range(epochs):

            store = (epoch == 0) if self.insert_first else (epoch == epochs - 1)
            total_loss = 0.0
            steps = 0

            for images, labels in train_loader:

                images = images.to(self.device)
                labels = labels.to(self.device)
                n = images.size(0)

                self.n_seen = max(self.n_seen, int(labels.max()) + 1)

                x_new = self._aug(self._mix_reconstructions(images))

                replay_a = self.buffer.sample(n, self.device, with_meta=True)
                replay_b = self.buffer.sample(n, self.device)

                if replay_a is None:
                    outputs = self.model(x_new)
                    loss = self._new_data_loss(outputs, labels)
                else:
                    xa, _, za, nsa = replay_a
                    xb, yb, _ = replay_b

                    batch = torch.cat(
                        [x_new, self._aug(xa), self._aug(xb)]
                    )
                    out_all = self.model(batch)
                    outputs, out_a, out_b = out_all.split(
                        [n, xa.size(0), xb.size(0)]
                    )

                    loss = (
                        self._new_data_loss(outputs, labels)
                        + self.alpha * self._dark_loss(out_a, za, nsa)
                        + self.beta * self.criterion(out_b, yb)
                    )

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                if scheduler is not None:
                    scheduler.step()

                total_loss += loss.item()
                steps += 1

                if store:
                    self.buffer.add_batch(
                        images, labels, outputs.detach(), n_seen=self.n_seen
                    )

            print(
                f"Epoch [{epoch + 1}/{epochs}], "
                f"Loss: {total_loss / max(steps, 1):.4f}, "
                f"Buffer: {len(self.buffer.images)}"
            )

        if self.refresh and len(self.buffer.images) > 0:
            refreshed = self.buffer.refresh_logits(
                self.model, self.device, self.n_seen
            )
            print(f"Refreshed stored logits of {refreshed} samples")

        counts = Counter(int(l) for l in self.buffer.labels)
        print("Buffer classes:", dict(sorted(counts.items())))
