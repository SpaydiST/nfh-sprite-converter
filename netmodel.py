import torch.nn as nn


class Net(nn.Module):
    """Маленькая свёрточная сеть: RGBA (консоль x1.25) [+ 3 канала Real-ESRGAN] -> RGBA как в оригинале."""

    def __init__(self, ch=48, n=8, in_ch=4):
        super().__init__()
        L = [nn.Conv2d(in_ch, ch, 3, padding=1), nn.ReLU()]
        for _ in range(n - 2):
            L += [nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU()]
        L += [nn.Conv2d(ch, 4, 3, padding=1)]
        self.f = nn.Sequential(*L)

    def forward(self, x):
        return (x[:, :4] + self.f(x)).clamp(0, 1)
