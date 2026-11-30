
import random
import torch
import torch.nn as nn


class ReplayBuffer:

    def __init__(self, capacity):
        self.capacity = capacity
        self.images = []
        self.labels = []
        self.logits = []
        self.seen = 0

    def add_batch(self, images, labels, logits):

        for image, label, logit in zip(images, labels, logits):

            self.seen += 1

            image = (
                image.detach().cpu()
                .mul(255).round().clamp(0, 255)
                .to(torch.uint8)
            )

            label = label.detach().cpu().to(torch.uint8)
            logit = logit.detach().cpu().to(torch.float32)

            if len(self.images) < self.capacity:
                self.images.append(image)
                self.labels.append(label)
                self.logits.append(logit)

            else:
                index = random.randrange(self.seen)

                if index < self.capacity:
                    self.images[index] = image
                    self.labels[index] = label
                    self.logits[index] = logit

    def sample(self, batch_size, device):

        if len(self.images) == 0:
            return None

        count = min(batch_size, len(self.images))
        indices = random.sample(range(len(self.images)), count)

        images = torch.stack(
            [self.images[i] for i in indices]
        ).float() / 255.0

        logits = torch.stack(
            [self.logits[i] for i in indices]
        )

        labels = torch.stack(
            [self.labels[i] for i in indices]
        ).long()

        return (
            images.to(device),
            labels.to(device),
            logits.to(device)
        )


class DER:

    def __init__(
        self,
        model,
        buffer_capacity,
        alpha=0.5,
        learning_rate=0.001,
        device="cpu"
    ):

        self.device = torch.device(device)
        self.model = model.to(self.device)

        self.buffer = ReplayBuffer(buffer_capacity)

        self.alpha = alpha
        self.criterion = nn.CrossEntropyLoss()

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate
        )

    def train_task(self, train_loader, epochs=1):

        self.model.train()

        for epoch in range(epochs):

            total_loss = 0

            for images, labels in train_loader:

                images = images.to(self.device)
                labels = labels.to(self.device)

                # Predictions on current task
                outputs = self.model(images)

                # Standard classification loss
                classification_loss = self.criterion(
                    outputs, labels
                )

                # Replay loss
                replay_loss = torch.tensor(
                    0.0, device=self.device
                )

                replay = self.buffer.sample(
                    batch_size=images.size(0),
                    device=self.device
                )

                if replay is not None:

                    replay_images, _, stored_logits = replay

                    replay_outputs = self.model(replay_images)

                    replay_loss = nn.functional.mse_loss(
                        replay_outputs, stored_logits
                    )

                # Combined DER loss
                loss = classification_loss + self.alpha * replay_loss

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()

                # Store current examples and their logits
                self.buffer.add_batch(
                    images,
                    labels,
                    outputs.detach()
                )

            average_loss = total_loss / len(train_loader)

            print(
                f"Epoch [{epoch + 1}/{epochs}], "
                f"Loss: {average_loss:.4f}, "
                f"Buffer: {len(self.buffer.images)}"
            )
