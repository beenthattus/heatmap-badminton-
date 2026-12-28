"""CNN hoi quy toa do chan A. Dung chung cho train va predict."""
import torch
import torch.nn as nn

CAO, RONG = 192, 320


def khoi(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                         nn.ReLU(), nn.MaxPool2d(2))


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(khoi(4, 32), khoi(32, 64), khoi(64, 96), khoi(96, 128), khoi(128, 160))
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(160 * 6 * 10, 128), nn.ReLU(), nn.Dropout(0.4),
                                nn.Linear(128, 2), nn.Sigmoid())

    def forward(self, x):
        """x: (N, 2, 192, 320) gia tri 0-1. Tu ghep them 2 kenh toa do (-1..1)."""
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, CAO, device=x.device),
                                torch.linspace(-1, 1, RONG, device=x.device), indexing="ij")
        toa_do = torch.stack([xx, yy]).expand(len(x), -1, -1, -1)
        return self.fc(self.conv(torch.cat([x, toa_do], dim=1)))
