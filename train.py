"""
    Один запуск навчання: траєкторія метрик і гостроти λH у CSV.
    Приклад: python train.py --dataset fmnist --arch mlp --opt sgdm --lr 0.03 --reg none --seed 0 --epochs 10
    Результат: runs/<run_id>/epochs.csv, sharpness.csv, meta.json
"""
import argparse, csv, json, os, platform, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

OPTIMIZERS = {
    "sgd":     lambda p, lr, wd: torch.optim.SGD(p, lr=lr, weight_decay=wd),
    "sgdm":    lambda p, lr, wd: torch.optim.SGD(p, lr=lr, momentum=0.9, weight_decay=wd),
    "rmsprop": lambda p, lr, wd: torch.optim.RMSprop(p, lr=lr, weight_decay=wd),
    "adagrad": lambda p, lr, wd: torch.optim.Adagrad(p, lr=lr, weight_decay=wd),
    "adam":    lambda p, lr, wd: torch.optim.Adam(p, lr=lr, weight_decay=wd),
    "adamw":   lambda p, lr, wd: torch.optim.AdamW(p, lr=lr, weight_decay=wd),
}
L2_WD = 5e-4      # коефіцієнт L2 для reg=l2 (зафіксовано в методиці)
DROPOUT_P = 0.2   # ймовірність dropout для reg=dropout
N_CLASSES = {"fmnist": 10, "cifar10": 10, "cifar100": 100}


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def build_model(arch, reg, in_ch, img, n_cls=10):
    """BatchNorm є лише при reg=bn. Dropout стоїть перед класифікатором."""
    bn = reg == "bn"
    drop = DROPOUT_P if reg == "dropout" else 0.0
    if arch == "mlp":
        dims = [in_ch * img * img, 256, 128]
        layers = [nn.Flatten()]
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b)] + ([nn.BatchNorm1d(b)] if bn else []) + [nn.ReLU()]
        layers += [nn.Dropout(drop), nn.Linear(dims[-1], n_cls)]
        return nn.Sequential(*layers)
    if arch == "cnn":
        layers, c = [], in_ch
        for o in (32, 64, 128):
            layers += [nn.Conv2d(c, o, 3, padding=1)]
            layers += [nn.BatchNorm2d(o)] if bn else []
            layers += [nn.ReLU(), nn.AvgPool2d(2)]
            c = o
        s = img // 8
        layers += [nn.Flatten(), nn.Dropout(drop), nn.Linear(128 * s * s, n_cls)]
        return nn.Sequential(*layers)
    raise ValueError(f"невідома архітектура: {arch}")


def load_data(name, aug, data_dir, train_n, seed_split=0, n_val=5000):
    """Повертає (train_set, val_set, probe_set, test_set, in_ch, img).

    Розподіл train/val фіксований (seed_split=0), щоб валідація не залежала від запуску.
    """
    if name == "fmnist":
        in_ch, img, ds = 1, 28, datasets.FashionMNIST
        base = [transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))]
        tr = [transforms.RandomCrop(28, padding=2)] if aug else []
    elif name == "cifar10":
        in_ch, img, ds = 3, 32, datasets.CIFAR10
        base = [transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))]
        tr = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()] if aug else []
    elif name == "cifar100":
        in_ch, img, ds = 3, 32, datasets.CIFAR100
        base = [transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))]
        tr = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()] if aug else []
    else:
        raise ValueError(f"невідомий датасет: {name}")

    train_aug = ds(data_dir, train=True, download=True, transform=transforms.Compose(tr + base))
    train_clean = ds(data_dir, train=True, download=True, transform=transforms.Compose(base))
    test = ds(data_dir, train=False, download=True, transform=transforms.Compose(base))

    perm = torch.randperm(len(train_clean), generator=torch.Generator().manual_seed(seed_split)).tolist()
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    if train_n and train_n > 0:
        tr_idx = tr_idx[:train_n]
    train_set = Subset(train_aug, tr_idx)
    val_set = Subset(train_clean, val_idx)
    probe_set = Subset(train_clean, tr_idx)  # фіксовані приклади для оцінки sharpness
    return train_set, val_set, probe_set, test, in_ch, img


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        out = model(x)
        loss_sum += F.cross_entropy(out, y, reduction="sum").item()
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
    return loss_sum / total, correct / total


def _power_iter(grads, params, iters, shift=0.0):
    v = [torch.randn_like(p) for p in params]
    nrm = torch.sqrt(sum((vi ** 2).sum() for vi in v))
    v = [vi / nrm for vi in v]
    lam = 0.0
    for _ in range(iters):
        hv = torch.autograd.grad(grads, params, grad_outputs=v, retain_graph=True)
        hv = [h + shift * vi for h, vi in zip(hv, v)]
        lam = sum((h * vi).sum() for h, vi in zip(hv, v)).item()
        nrm = torch.sqrt(sum((h ** 2).sum() for h in hv)).item() + 1e-12
        v = [h.detach() / nrm for h in hv]
    return lam


def sharpness(model, x, y, iters, dev):
    """Найбільше (алгебраїчно) власне значення гессіана λH.

    Степеневий метод знаходить власне значення з найбільшим модулем. Якщо воно від'ємне,
    спектр зсувається на c=|λ1|, і другий прогін дає λmax. Гессіан не формується явно.
    BatchNorm працює в train-режимі, dropout вимикається, буфери BN відновлюються.
    """
    saved = {k: v.clone() for k, v in model.named_buffers()}
    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    loss = F.cross_entropy(model(x), y)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    lam1 = _power_iter(grads, params, iters, 0.0)
    if lam1 < 0:
        c = -lam1
        lam = _power_iter(grads, params, iters, c) - c
    else:
        lam = lam1
    with torch.no_grad():
        for k, b in model.named_buffers():
            b.copy_(saved[k])
    model.train()
    return lam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="fmnist", choices=["fmnist", "cifar10", "cifar100"])
    ap.add_argument("--arch", default="mlp", choices=["mlp", "cnn"])
    ap.add_argument("--opt", default="sgdm", choices=list(OPTIMIZERS))
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--reg", default="none", choices=["none", "l2", "dropout", "bn", "aug"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--train_n", type=int, default=0, help="0 = усі 55 000 (або 45 000 для CIFAR)")
    ap.add_argument("--probe_n", type=int, default=512)
    ap.add_argument("--sharp_every", type=int, default=100, help="кроків між вимірюваннями λH")
    ap.add_argument("--power_iters", type=int, default=20)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    ap.add_argument("--data_dir", default="./data")
    ap.add_argument("--out_dir", default="runs")
    ap.add_argument("--run_id", default="")
    a = ap.parse_args()

    run_id = a.run_id or f"{a.dataset}_{a.arch}_{a.opt}_lr{a.lr:g}_{a.reg}_s{a.seed}"
    out = os.path.join(a.out_dir, run_id)
    os.makedirs(out, exist_ok=True)

    if a.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available()
                           else "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        dev = torch.device(a.device)

    set_seed(a.seed)
    train_set, val_set, probe_set, test_set, in_ch, img = load_data(
        a.dataset, a.reg == "aug", a.data_dir, a.train_n)
    model = build_model(a.arch, a.reg, in_ch, img, N_CLASSES[a.dataset]).to(dev)
    wd = L2_WD if a.reg == "l2" else 0.0
    opt = OPTIMIZERS[a.opt](model.parameters(), a.lr, wd)
    loss_fn = nn.CrossEntropyLoss()

    gen = torch.Generator().manual_seed(a.seed)
    train_loader = DataLoader(train_set, batch_size=a.batch, shuffle=True, generator=gen)
    val_loader = DataLoader(val_set, batch_size=512)
    test_loader = DataLoader(test_set, batch_size=512)
    px, py = next(iter(DataLoader(probe_set, batch_size=a.probe_n)))
    px, py = px.to(dev), py.to(dev)

    params = list(model.parameters())
    epoch_rows, sharp_rows = [], []
    status, step = "ok", 0
    step_rows = []  # втрата на кожному кроці: steps.csv (для графіків збіжності і розбіжності)

    vl, va = evaluate(model, val_loader, dev)
    epoch_rows.append(dict(epoch=0, step=0, train_loss=np.nan, val_loss=vl, val_acc=va,
                           grad_norm=np.nan, update_norm=np.nan, time_s=0.0))
    sharp_rows.append(dict(step=0, sharpness=sharpness(model, px, py, a.power_iters, dev)))

    for ep in range(1, a.epochs + 1):
        model.train()
        t0 = time.time()
        losses, gns, uns = [], [], []
        for x, y in train_loader:
            x, y = x.to(dev), y.to(dev)
            before = [p.detach().clone() for p in params]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            if not torch.isfinite(loss):
                step_rows.append(dict(step=step, loss=float("nan")))
                status = "diverged"
                break
            loss.backward()
            gns.append(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in params)).item())
            opt.step()
            uns.append(torch.sqrt(sum(((p.detach() - b) ** 2).sum()
                                      for p, b in zip(params, before))).item())
            losses.append(loss.item())
            step_rows.append(dict(step=step, loss=losses[-1]))
            step += 1
            if a.sharp_every and step % a.sharp_every == 0:
                sharp_rows.append(dict(step=step, sharpness=sharpness(model, px, py, a.power_iters, dev)))
        if status == "diverged":
            break
        vl, va = evaluate(model, val_loader, dev)
        epoch_rows.append(dict(epoch=ep, step=step, train_loss=float(np.mean(losses)),
                               val_loss=vl, val_acc=va, grad_norm=float(np.mean(gns)),
                               update_norm=float(np.mean(uns)), time_s=time.time() - t0))
        if not np.isfinite(vl):
            status = "diverged"
            break
        print(f"[{run_id}] epoch {ep}/{a.epochs} val_acc={va:.4f} val_loss={vl:.4f}", flush=True)

    test_acc = None
    if status == "ok":
        _, test_acc = evaluate(model, test_loader, dev)

    with open(os.path.join(out, "epochs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(epoch_rows[0].keys()))
        w.writeheader(); w.writerows(epoch_rows)
    with open(os.path.join(out, "sharpness.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "sharpness"])
        w.writeheader(); w.writerows(sharp_rows)
    with open(os.path.join(out, "steps.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "loss"])
        w.writeheader(); w.writerows(step_rows)

    meta = dict(run_id=run_id, args=vars(a), status=status, test_acc=test_acc,
                device=str(dev), torch=torch.__version__, python=platform.python_version(),
                platform=platform.platform(), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[{run_id}] done: status={status} test_acc={test_acc}", flush=True)


if __name__ == "__main__":
    main()
