import math

import torch
import torch.nn as nn
import torch.nn.functional as F

KT_DEFAULT = 40


def stat_rows(kt, n_t):
    return math.ceil((kt * kt + kt) / n_t)


def fft_length(n):
    m = n
    while True:
        r = m
        for q in (2, 3, 5):
            while r % q == 0:
                r //= q
        if r == 1:
            return m
        m += 1


def pack(x, kt=KT_DEFAULT, block=64):
    n, c, t = x.shape
    pad = kt // 2
    out_len = t + 2 * pad - kt + 1
    rows = stat_rows(kt, t)
    extra = torch.zeros(n, rows * t, dtype=x.dtype)
    for s in range(0, n, block):
        xp = F.pad(x[s:s + block].double(), (pad, pad))
        u = xp.unfold(2, kt, 1)[:, :, :out_len]
        b = u.shape[0]
        flat = u.reshape(b, c * out_len, kt)
        gram = torch.bmm(flat.transpose(1, 2), flat)
        first = flat.sum(dim=1)
        extra[s:s + b, :kt] = first.to(x.dtype)
        extra[s:s + b, kt:kt + kt * kt] = gram.reshape(b, -1).to(x.dtype)
    return torch.cat([x, extra.reshape(n, rows, t)], dim=1)


class EEGNetBN(nn.Module):
    def __init__(self, n_ch, n_t, n_classes, batch_stats=False, f1=8, d=2, f2=16, kt=40, ks=16, p=0.25):
        super().__init__()
        track = not batch_stats
        self.conv_t = nn.Conv2d(1, f1, (1, kt), padding=(0, kt // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(f1, track_running_stats=track)
        self.conv_s = nn.Conv2d(f1, f1 * d, (n_ch, 1), groups=f1, bias=False)
        self.bn2 = nn.BatchNorm2d(f1 * d, track_running_stats=track)
        self.conv_d = nn.Conv2d(f1 * d, f1 * d, (1, ks), padding=(0, ks // 2), groups=f1 * d, bias=False)
        self.conv_p = nn.Conv2d(f1 * d, f2, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(f2, track_running_stats=track)
        self.drop = nn.Dropout(p)
        with torch.no_grad():
            self.eval()
            z = self.features(torch.zeros(2, n_ch, n_t))
            self.train()
        self.head = nn.Linear(z.shape[1], n_classes)

    def features(self, x):
        h = self.bn1(self.conv_t(x.unsqueeze(1)))
        h = self.drop(F.avg_pool2d(F.elu(self.bn2(self.conv_s(h))), (1, 4)))
        h = self.drop(F.avg_pool2d(F.elu(self.bn3(self.conv_p(self.conv_d(h)))), (1, 8)))
        return h.flatten(1)

    def forward(self, x):
        return self.head(self.features(x))


def bn_names(model):
    mods = [n for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)]
    return {k for k in model.state_dict() if k.rsplit(".", 1)[0] in mods}


class FastEEGNet(EEGNetBN):
    def __init__(self, n_rows, n_t, n_classes, batch_stats=False, kt=KT_DEFAULT, **kw):
        self.kt = kt
        self.n_ch = n_rows - stat_rows(kt, n_t)
        super().__init__(self.n_ch, n_t, n_classes, batch_stats=batch_stats, kt=kt, **kw)

    def first_block(self, x):
        kt = self.kt
        if x.shape[1] == self.n_ch:
            x = pack(x, kt)
        sig = x[:, :self.n_ch]
        b, c, t = sig.shape
        extra = x[:, self.n_ch:].reshape(b, -1)
        h = self.conv_t.weight[:, 0, 0, :]
        f1 = h.shape[0]
        bn = self.bn1
        if self.training or not bn.track_running_stats:
            count = b * c * (t + 2 * (kt // 2) - kt + 1)
            first = extra[:, :kt].double().sum(dim=0)
            gram = extra[:, kt:kt + kt * kt].double().sum(dim=0).reshape(kt, kt)
            hd = h.double()
            mean = (hd @ first) / count
            var = ((hd @ gram) * hd).sum(dim=1) / count - mean * mean
            var = var.clamp_min(0.0)
            if self.training and bn.track_running_stats:
                with torch.no_grad():
                    bn.num_batches_tracked += 1
                    bn.running_mean.mul_(1 - bn.momentum).add_(bn.momentum * mean.to(h.dtype))
                    bn.running_var.mul_(1 - bn.momentum).add_(bn.momentum * (var * count / (count - 1)).to(h.dtype))
            mean, var = mean.to(h.dtype), var.to(h.dtype)
        else:
            mean, var = bn.running_mean, bn.running_var
        scale = bn.weight / torch.sqrt(var + bn.eps)
        shift = bn.bias - scale * mean
        ws = self.conv_s.weight[:, 0, :, 0]
        d = ws.shape[0] // f1
        mixed = torch.matmul(ws, sig)
        pad = kt // 2
        size = fft_length(t + kt - 1)
        spec = torch.fft.rfft(h.flip(1), size).repeat_interleave(d, dim=0)
        full = torch.fft.irfft(torch.fft.rfft(mixed, size) * spec, size)
        z = full[..., kt - 1 - pad:t + pad]
        out = z * scale.repeat_interleave(d).view(1, -1, 1) + (shift.repeat_interleave(d) * ws.sum(dim=1)).view(1, -1, 1)
        return out.unsqueeze(2)

    def features(self, x):
        h = self.first_block(x)
        h = self.drop(F.avg_pool2d(F.elu(self.bn2(h)), (1, 4)))
        h = self.drop(F.avg_pool2d(F.elu(self.bn3(self.conv_p(self.conv_d(h)))), (1, 8)))
        return h.flatten(1)
