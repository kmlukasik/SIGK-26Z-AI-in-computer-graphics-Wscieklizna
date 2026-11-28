"""cGAN models for neural rendering (Phong illumination model).

Generator: 128x128 U-Net. At every scale the maps of pixel positions relative to the sphere
and the conditioning vector (broadcast over all pixels) are concatenated to the features.
Discriminator: PatchGAN with spectral normalization.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

SN = nn.utils.spectral_norm


def cond_planes(maps, cond, size):
    """Maps (B,3,H,W) + conditioning vector (B,C) broadcast spatially, at resolution `size`."""
    m = maps if maps.shape[-1] == size else F.interpolate(
        maps, size=(size, size), mode='bilinear', align_corners=False)
    c = cond[:, :, None, None].expand(-1, -1, size, size)
    return torch.cat([m, c], dim=1)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
            nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU())

    def forward(self, x):
        return self.net(x)


class Generator(nn.Module):
    """(cond, maps) -> RGBA image (B,4,128,128): RGB in [-1,1] (tanh), alpha in [0,1] (sigmoid)."""

    def __init__(self, cond_dim, base=32):
        super().__init__()
        s = 3 + cond_dim
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        self.enc1 = ConvBlock(s, c1)         # 128x128
        self.enc2 = ConvBlock(c1 + s, c2)    # 64x64
        self.enc3 = ConvBlock(c2 + s, c3)    # 32x32
        self.enc4 = ConvBlock(c3 + s, c4)    # 16x16
        self.dec3 = ConvBlock(c4 + c3, c3)   # 32x32
        self.dec2 = ConvBlock(c3 + c2, c2)   # 64x64
        self.dec1 = ConvBlock(c2 + c1, c1)   # 128x128
        self.out = nn.Conv2d(c1, 4, 3, padding=1)
        self.down = nn.AvgPool2d(2)

    @staticmethod
    def up(x):
        return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)

    def forward(self, cond, maps):
        p128 = cond_planes(maps, cond, 128)
        p64 = cond_planes(maps, cond, 64)
        p32 = cond_planes(maps, cond, 32)
        p16 = cond_planes(maps, cond, 16)
        e1 = self.enc1(p128)
        e2 = self.enc2(torch.cat([self.down(e1), p64], 1))
        e3 = self.enc3(torch.cat([self.down(e2), p32], 1))
        e4 = self.enc4(torch.cat([self.down(e3), p16], 1))
        d3 = self.dec3(torch.cat([self.up(e4), e3], 1))
        d2 = self.dec2(torch.cat([self.up(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], 1))
        o = self.out(d1)
        return torch.cat([torch.tanh(o[:, :3]), torch.sigmoid(o[:, 3:4])], dim=1)


class Discriminator(nn.Module):
    """PatchGAN: (RGBA image, cond, maps) -> 16x16 map of patch scores."""

    def __init__(self, cond_dim, base=64):
        super().__init__()
        cin = 4 + 3 + cond_dim
        self.net = nn.Sequential(
            SN(nn.Conv2d(cin, base, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            SN(nn.Conv2d(base, base * 2, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            SN(nn.Conv2d(base * 2, base * 4, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            SN(nn.Conv2d(base * 4, 1, 3, 1, 1)))

    def forward(self, image, cond, maps):
        return self.net(torch.cat([image, cond_planes(maps, cond, 128)], dim=1))
