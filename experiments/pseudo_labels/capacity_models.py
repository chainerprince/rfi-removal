"""Larger versions of the verified axial-context CNN and U-Net."""
from torch import nn
from .context_models import ContextSegmentationModel


class CapacitySegmentationModel(ContextSegmentationModel):
    """Keep context/pooling/skips identical; increase width and convolutions per block."""
    def __init__(self, use_skips=False, base=16, convolutions_per_block=4):
        if base < 1 or convolutions_per_block < 2:
            raise ValueError("Require positive width and at least two convolutions per block.")
        super().__init__(use_skips=use_skips, base=base, in_channels=4, out_channels=2)
        for block in [self.enc1, self.enc2, self.bottleneck, self.dec2, self.dec1]:
            channels = block.layers[2].out_channels
            for _ in range(convolutions_per_block - 2):
                block.layers.append(nn.Conv2d(channels, channels, 3, padding=1))
                block.layers.append(nn.ReLU(inplace=True))
