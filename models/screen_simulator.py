"""Compatibility facade for the raw PIMoG reference operator recipe.

This old API accepts the reference raw range rather than the current training
boundary's [0, 1] range. Compose the same operators without adding clamping,
range conversion, probability draws or a display-specific module.
"""
import torch.nn as nn
from NOISE_LAYER import OrderedDegradationBranch


class ScreenShootingSimulator(nn.Module):
    """Preserve the old raw-reference API using the shared operator library."""

    def __init__(self):
        super().__init__()
        recipe = OrderedDegradationBranch("branch_1")
        self.operators = recipe.operators

    def forward(self, x):
        context = {"reference": x}
        for operator in self.operators:
            x = operator(x, context)
        return x
