import torch
import torch.nn as nn


class CNNClassifier(nn.Module):

    def __init__(self, num_classes=10, batch_norm=False):
        super().__init__()

        def block(c_in, c_out):
            layers = [nn.Conv2d(c_in, c_out, kernel_size=3, padding=1)]
            if batch_norm:
                layers.append(nn.BatchNorm2d(c_out))
            layers += [nn.ReLU(), nn.MaxPool2d(2)]
            return layers

        # With batch_norm=False the layer order/indices are identical to the
        # original, so existing .pth checkpoints still load.
        self.features = nn.Sequential(
            *block(3, 32),
            *block(32, 64),
            *block(64, 128),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
