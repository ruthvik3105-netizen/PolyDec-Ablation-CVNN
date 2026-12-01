"""Small complex-valued reconstruction autoencoder for controlled LPS ablations."""
from torch import nn
from .sampling import ComplexConv2d, complex_relu, PolyphaseDownsample, PolyphaseUpsample


class ComplexAutoencoder(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=8, projection='polydec', degree=2, tau=1.0, scorer_channels=4):
        super().__init__()
        self.encoder = ComplexConv2d(in_channels, hidden_channels)
        self.down = PolyphaseDownsample(hidden_channels, projection, degree, tau, scorer_channels)
        self.bottleneck = ComplexConv2d(hidden_channels, hidden_channels)
        self.up = PolyphaseUpsample()
        self.decoder = ComplexConv2d(hidden_channels, in_channels)

    def forward(self, x):
        x = complex_relu(self.encoder(x))
        x, weights = self.down(x)
        x = complex_relu(self.bottleneck(x))
        x = self.up(x, weights)
        return self.decoder(x)
