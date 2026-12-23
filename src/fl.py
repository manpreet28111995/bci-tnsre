import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from sklearn.metrics import roc_auc_score, roc_curve

from accountant import epsilon
from config import (BATCH, CLIP, DELTA, LOCAL_EPOCHS, LOCAL_LR, PROX_MU, Q_CLIENTS, ROUNDS, SERVER_LR)
from models import EEGNet


def tensors(client, split):
    idx = client[split]
    x = torch.from_numpy(client["x"][idx])
    y = torch.from_numpy(client["y"][idx]).long()
    return x, y


def get_vec(model):
    return parameters_to_vector(model.parameters()).detach().clone()


def set_vec(model, vec):
    vector_to_parameters(vec.clone(), model.parameters())


def local_update(model, w_global, x, y, epochs, lr, batch, gen, mu=0.0):
    set_vec(model, w_global)
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    n = x.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for s in range(0, n, batch):
            ib = perm[s:s + batch]
            opt.zero_grad()
            loss = F.cross_entropy(model(x[ib]), y[ib])
            loss.backward()
            if mu > 0:
                with torch.no_grad():
                    off = 0
                    for p in model.parameters():
                        k = p.numel()
                        p.grad.add_(mu * (p - w_global[off:off + k].view_as(p)))
                        off += k
            opt.step()
    return get_vec(model) - w_global


def local_update_dpsgd(model, w_global, x, y, epochs, lr, q_s, clip_s, z_s, gen):
    set_vec(model, w_global)
    model.train()
    names = [n for n, _ in model.named_parameters()]
    n = x.shape[0]
    steps = int(round(1.0 / q_s)) * epochs

    def loss_fn(p, xi, yi):
        out = functional_call(model, p, (xi.unsqueeze(0),))
        return F.cross_entropy(out, yi.unsqueeze(0))

    g_fn = vmap(grad(loss_fn), in_dims=(None, 0, 0), randomness="different")
    for _ in range(steps):
        mask = torch.rand(n, generator=gen) < q_s
        params = {k: p.detach() for k, p in model.named_parameters()}
        d = sum(p.numel() for p in model.parameters())
        if mask.any():
            gs = g_fn(params, x[mask], y[mask])
            flat = torch.cat([gs[k].reshape(gs[k].shape[0], -1) for k in names], dim=1)
            nrm = flat.norm(dim=1, keepdim=True).clamp_min(1e-12)
            flat = flat * torch.clamp(clip_s / nrm, max=1.0)
            total = flat.sum(0)
        else:
            total = torch.zeros(d)
        total = total + z_s * clip_s * torch.randn(d, generator=gen)
        step = total / (q_s * n)
        with torch.no_grad():
            off = 0
            for p in model.parameters():
                k = p.numel()
                p.add_(-lr * step[off:off + k].view_as(p))
                off += k
    return get_vec(model) - w_global


def run_federation(train_clients, method, seed, rounds=ROUNDS, q=Q_CLIENTS, clip=CLIP, z=0.0, epochs=LOCAL_EPOCHS,
                   lr=LOCAL_LR, batch=BATCH, mu=PROX_MU, sample_z=0.0, sample_clip=1.0, sample_q=0.5,
                   server_lr=SERVER_LR, callback=None):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    gen = torch.Generator().manual_seed(seed + 17)
    model = EEGNet()
    w = get_vec(model)
    d = w.numel()
    data = [tensors(c, "train") for c in train_clients]
    n_clients = len(train_clients)
    for r in range(rounds):
        if method in ("fedavg", "fedprox", "dpfedavg", "dpsgd"):
            sel = np.where(rng.rand(n_clients) < q)[0]
        else:
            raise ValueError(method)
        deltas = []
        for i in sel:
            x, y = data[i]
            if method == "dpsgd":
                dl = local_update_dpsgd(model, w, x, y, epochs, lr, sample_q, sample_clip, sample_z, gen)
            else:
                dl = local_update(model, w, x, y, epochs, lr, batch, gen, mu=mu if method == "fedprox" else 0.0)
            deltas.append(dl)
        if method == "dpfedavg":
            total = torch.zeros(d)
            for dl in deltas:
                total += dl * min(1.0, clip / max(dl.norm().item(), 1e-12))
            total = total + z * clip * torch.randn(d, generator=gen)
            upd = total / (q * n_clients)
        elif deltas:
            upd = torch.stack(deltas).mean(0)
        else:
            upd = torch.zeros(d)
        w = w + server_lr * upd
        if callback is not None:
            callback(r, w)
    set_vec(model, w)
    return model


@torch.no_grad()
def predict(model, x):
    model.eval()
    outs = []
    for s in range(0, x.shape[0], 128):
        outs.append(model(x[s:s + 128]))
    return torch.cat(outs)


def accuracy(model, client, split):
    x, y = tensors(client, split)
    return (predict(model, x).argmax(1) == y).float().mean().item()


def per_trial_loss(model, client, split):
    x, y = tensors(client, split)
    return F.cross_entropy(predict(model, x), y, reduction="none").numpy()


def tpr_at_fpr(y_true, score, fpr_level):
    fpr, tpr, _ = roc_curve(y_true, score)
    return float(np.interp(fpr_level, fpr, tpr))


def membership_metrics(model, train_clients, test_clients):
    m_loss, h_loss = [], []
    for c in train_clients:
        m_loss.append(per_trial_loss(model, c, "train"))
        h_loss.append(per_trial_loss(model, c, "held"))
    m_loss, h_loss = np.concatenate(m_loss), np.concatenate(h_loss)
    y = np.r_[np.ones_like(m_loss), np.zeros_like(h_loss)]
    s = -np.r_[m_loss, h_loss]
    trial_auc = float(roc_auc_score(y, s))
    trial_tpr = tpr_at_fpr(y, s, 0.01)
    mem_p = [-np.mean(np.r_[per_trial_loss(model, c, "train"), per_trial_loss(model, c, "held")]) for c in train_clients]
    non_p = []
    for c in test_clients:
        x = torch.from_numpy(c["x"])
        yy = torch.from_numpy(c["y"]).long()
        non_p.append(-F.cross_entropy(predict(model, x), yy).item())
    yp = np.r_[np.ones(len(mem_p)), np.zeros(len(non_p))]
    patient_auc = float(roc_auc_score(yp, np.r_[mem_p, non_p]))
    return {"mia_trial_auc": trial_auc, "mia_trial_tpr1": trial_tpr, "mia_patient_auc": patient_auc}


def unseen_accuracies(model, test_clients):
    out = []
    for c in test_clients:
        x = torch.from_numpy(c["x"])
        y = torch.from_numpy(c["y"]).long()
        out.append((predict(model, x).argmax(1) == y).float().mean().item())
    return out


def seen_heldout_accuracy(model, train_clients):
    return float(np.mean([accuracy(model, c, "held") for c in train_clients]))


def client_epsilon(z, rounds=ROUNDS, q=Q_CLIENTS, delta=DELTA):
    return epsilon(z, q, rounds, delta)


def sample_epsilon(z_s, rounds=ROUNDS, epochs=LOCAL_EPOCHS, q_s=0.5, delta=DELTA):
    steps = rounds * int(round(1.0 / q_s)) * epochs
    return epsilon(z_s, q_s, steps, delta)


def train_central(train_clients, seed, epochs=40, lr=3e-3, batch=32):
    torch.manual_seed(seed)
    model = EEGNet()
    xs, ys = zip(*[tensors(c, "train") for c in train_clients])
    x, y = torch.cat(xs), torch.cat(ys)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed + 5)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(x.shape[0], generator=gen)
        for s in range(0, x.shape[0], batch):
            ib = perm[s:s + batch]
            opt.zero_grad()
            F.cross_entropy(model(x[ib]), y[ib]).backward()
            opt.step()
    return model


def train_local_only(client, seed, epochs=40, lr=3e-3, batch=16):
    torch.manual_seed(seed)
    model = EEGNet()
    x, y = tensors(client, "train")
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed + 5)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(x.shape[0], generator=gen)
        for s in range(0, x.shape[0], batch):
            ib = perm[s:s + batch]
            opt.zero_grad()
            F.cross_entropy(model(x[ib]), y[ib]).backward()
            opt.step()
    return model
