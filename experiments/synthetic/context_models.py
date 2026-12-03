"""Axial-context CNN/U-Net with local and array-mean input channels."""
import torch
from torch import nn
from .models import DoubleConv


class AxialContext(nn.Module):
    """Broadcast time/frequency averages, then fuse them with local features."""
    def __init__(self, channels):
        super().__init__()
        self.mix = nn.Sequential(nn.Conv2d(3 * channels, channels, 1), nn.ReLU(inplace=True))

    def forward(self, z):
        time_avg = z.mean(dim=2, keepdim=True).expand_as(z)
        freq_avg = z.mean(dim=3, keepdim=True).expand_as(z)
        return z + self.mix(torch.cat([z, time_avg, freq_avg], dim=1))


class LogitAxialMix(nn.Module):
    """Learn a convex mixture of local logits and their two axial averages."""
    def __init__(self):
        super().__init__()
        self.weight_logits = nn.Parameter(torch.zeros(3))

    def forward(self, logits):
        time_avg = logits.mean(dim=2, keepdim=True).expand_as(logits)
        freq_avg = logits.mean(dim=3, keepdim=True).expand_as(logits)
        w = torch.softmax(self.weight_logits, dim=0)
        return w[0] * logits + w[1] * time_avg + w[2] * freq_avg


class ContextSegmentationModel(nn.Module):
    """Reference axial CNN; optionally concatenate U-Net encoder skip features.

    Default inputs: local B, local A, 96-antenna mean B, 96-antenna mean A.
    Outputs remain independent local-antenna B/A logits; targets are never averaged.
    """
    def __init__(self, use_skips=False, base=8, in_channels=4, out_channels=2):
        super().__init__()
        self.use_skips = use_skips
        self.enc1 = DoubleConv(in_channels, base)
        self.enc2 = DoubleConv(base, 2 * base)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(2 * base, 4 * base)
        self.up2 = nn.ConvTranspose2d(4 * base, 2 * base, 2, stride=2)
        self.dec2 = DoubleConv(4 * base if use_skips else 2 * base, 2 * base)
        self.up1 = nn.ConvTranspose2d(2 * base, base, 2, stride=2)
        self.dec1 = DoubleConv(2 * base if use_skips else base, base)
        self.output = nn.Conv2d(base, out_channels, 1)
        self.ctx1 = AxialContext(base)
        self.ctx2 = AxialContext(2 * base)
        self.ctx3 = AxialContext(4 * base)
        self.logit_mix = LogitAxialMix()

    def forward(self, x):
        e1 = self.ctx1(self.enc1(x))
        e2 = self.ctx2(self.enc2(self.pool(e1)))
        z = self.ctx3(self.bottleneck(self.pool(e2)))
        z = self.up2(z)
        z = self.dec2(torch.cat([z, e2], dim=1) if self.use_skips else z)
        z = self.up1(z)
        z = self.dec1(torch.cat([z, e1], dim=1) if self.use_skips else z)
        return self.logit_mix(self.output(z))
