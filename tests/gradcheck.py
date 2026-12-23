import torch
import torch.nn.functional as F


import eegnet

torch.set_num_threads(1)
torch.manual_seed(0)
x = torch.randn(16, 13, 400).double()
y = torch.randint(0, 2, (16,))
packed = eegnet.pack(x)
torch.manual_seed(1)
ref = eegnet.EEGNetBN(13, 400, 2, batch_stats=True).double()
fast = eegnet.FastEEGNet(packed.shape[1], 400, 2, batch_stats=True).double()
fast.load_state_dict(ref.state_dict())
torch.manual_seed(2)
F.cross_entropy(ref(x), y).backward()
torch.manual_seed(2)
F.cross_entropy(fast(packed), y).backward()
for (n, p), q in zip(ref.named_parameters(), fast.parameters()):
    print("%-14s grad %.2e  diff %.2e" % (n, float(p.grad.abs().max()), float((p.grad - q.grad).abs().max())))
