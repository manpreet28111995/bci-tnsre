import torch
import torch.nn as nn

from config import D, DROPOUT, F1, F2, KS, KT, N_CH, N_SAMPLES


class EEGNet(nn.Module):
    def __init__(self, n_ch=N_CH, n_t=N_SAMPLES, n_classes=2, f1=F1, d=D, f2=F2, kt=KT, ks=KS, p=DROPOUT):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv2d(1, f1, (1, kt), padding=(0, kt // 2), bias=False),
            nn.GroupNorm(1, f1),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(f1, f1 * d, (n_ch, 1), groups=f1, bias=False),
            nn.GroupNorm(1, f1 * d),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(p),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(f1 * d, f1 * d, (1, ks), padding=(0, ks // 2), groups=f1 * d, bias=False),
            nn.Conv2d(f1 * d, f2, 1, bias=False),
            nn.GroupNorm(1, f2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(p),
        )
        with torch.no_grad():
            z = self.separable(self.spatial(self.temporal(torch.zeros(1, 1, n_ch, n_t))))
        self.head = nn.Linear(z.numel(), n_classes)

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        z = self.separable(self.spatial(self.temporal(x)))
        return self.head(z.flatten(1))


def n_params(model):
    return sum(p.numel() for p in model.parameters())
