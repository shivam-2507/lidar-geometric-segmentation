"""Small standard-convolution encoder/decoder; static TensorRT-friendly shapes."""
import torch
from torch import nn
from torch.nn import functional as F


def block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class RangeNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        c = config.channels
        self.stem = block(4, c)
        self.down1 = block(c, 2*c, 2)
        self.down2 = nn.Sequential(block(2*c, 4*c, 2), block(4*c, 4*c))
        self.reduce = nn.Conv2d(4*c, 2*c, 1)
        self.decode = block(2*c, 2*c)
        self.head = nn.Conv2d(2*c, 1, 1)

    def forward(self, x):
        skip = self.down1(self.stem(x))
        low = self.down2(skip)
        decoded = self.decode(F.interpolate(self.reduce(low), size=skip.shape[-2:],
                                            mode='nearest') + skip)
        return F.interpolate(self.head(decoded), size=x.shape[-2:], mode='nearest')
