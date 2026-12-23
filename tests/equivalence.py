import copy
import json
import sys
import time

import torch
import torch.nn.functional as F


import eegnet

torch.set_num_threads(1)
torch.set_flush_denormal(True)
torch.manual_seed(0)


def check(c, t, nc, batch, batch_stats):
    x = torch.randn(batch, c, t) * 0.9 + 0.05
    y = torch.randint(0, nc, (batch,))
    torch.manual_seed(1)
    ref = eegnet.EEGNetBN(c, t, nc, batch_stats=batch_stats).double()
    packed = eegnet.pack(x.double())
    torch.manual_seed(1)
    fast = eegnet.FastEEGNet(packed.shape[1], t, nc, batch_stats=batch_stats).double()
    fast.load_state_dict(ref.state_dict())
    out = {}
    for mode in ("train", "eval"):
        getattr(ref, mode)()
        getattr(fast, mode)()
        torch.manual_seed(2)
        a = ref(x.double())
        torch.manual_seed(2)
        b = fast(packed)
        out[mode + "_logit_maxdiff"] = float((a - b).abs().max())
        if mode == "train":
            F.cross_entropy(a, y).backward()
            F.cross_entropy(b, y).backward()
            out["grad_maxreldiff"] = max(float((p.grad - q.grad).abs().max() / (p.grad.abs().max() + 1e-12)) for p, q in zip(ref.parameters(), fast.parameters()))
    out["buffer_maxdiff"] = max([float((p.double() - q.double()).abs().max()) for p, q in zip(ref.buffers(), fast.buffers())] or [0.0])
    return out


def timing(c, t, nc, batch, cls, xin):
    torch.manual_seed(1)
    m = cls(xin.shape[1], t, nc, batch_stats=True)
    opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9)
    y = torch.randint(0, nc, (batch,))
    best = 1e9
    for _ in range(4):
        t0 = time.perf_counter()
        for _ in range(25):
            opt.zero_grad()
            F.cross_entropy(m(xin), y).backward()
            opt.step()
        best = min(best, (time.perf_counter() - t0) / 25)
    return best * 1000


for c, t, nc, batch in [(22, 320, 4, 32), (15, 400, 2, 16), (13, 400, 2, 32)]:
    for bs in (False, True):
        print(json.dumps({"channels": c, "batch_stats": bs, **check(c, t, nc, batch, bs)}))
    x = torch.randn(batch, c, t)
    a = timing(c, t, nc, batch, eegnet.EEGNetBN, x)
    b = timing(c, t, nc, batch, eegnet.FastEEGNet, eegnet.pack(x))
    print(json.dumps({"channels": c, "batch": batch, "ms_reference": round(a, 2), "ms_fast": round(b, 2), "speedup": round(a / b, 2)}))
