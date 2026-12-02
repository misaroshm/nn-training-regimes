"""Графіки траєкторій навчання: збіжність, колапс, розбіжність і еволюція sharpness.

    Читає runs/ (epochs.csv, sharpness.csv) і runs_traj/ (додатково steps.csv для розбіжних запусків).
    Виводить PNG 300 dpi у results/trajectories/.
"""
import glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS, TRAJ = "runs", "runs_traj"
OUT = os.path.join("results", "trajectories")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def fmt(x):
    return f"{x:g}".replace(".", ",")


def index(root):
    idx = {}
    for d in glob.glob(os.path.join(root, "*")):
        mp = os.path.join(d, "meta.json")
        if not os.path.exists(mp):
            continue
        a = json.load(open(mp, encoding="utf-8"))["args"]
        idx[(a["dataset"], a["arch"], a["opt"], float(a["lr"]), a["reg"], int(a["seed"]))] = d
    return idx


def read(d, name):
    p = os.path.join(d, name)
    return pd.read_csv(p) if os.path.exists(p) else None


R, T = index(RUNS), index(TRAJ)


def get(idx, opt, lr, reg, ds="fmnist", arch="mlp", seed=0):
    return idx.get((ds, arch, opt, float(lr), reg, seed))


def label(opt, lr, reg):
    return f"{opt}, η = {fmt(lr)}, {reg}"


# 1. Збіжність і колапс: валідаційна втрата і точність по епохах
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
items = [("sgd", 0.1, "none"), ("sgdm", 0.3, "none"), ("adam", 0.1, "none"), ("sgd", 0.5, "aug")]
for opt, lr, reg in items:
    d = get(R, opt, lr, reg)
    ep = read(d, "epochs.csv") if d else None
    if ep is None:
        continue
    ep = ep[ep.epoch > 0]
    a1.plot(ep.epoch, ep.val_loss, marker="o", ms=3, label=label(opt, lr, reg))
    a2.plot(ep.epoch, ep.val_acc, marker="o", ms=3, label=label(opt, lr, reg))
a2.axhline(0.1, color="gray", ls=":", lw=1)
a2.text(0.3, 0.12, "рівень випадкового вгадування", color="gray", fontsize=8)
a1.set_xlabel("Епоха"); a1.set_ylabel("Валідаційна втрата")
a2.set_xlabel("Епоха"); a2.set_ylabel("Валідаційна точність")
a1.set_title("Втрата"); a2.set_title("Точність")
a2.legend(fontsize=8, loc="center right")
for a in (a1, a2):
    a.grid(alpha=0.3)
fig.suptitle("Fashion-MNIST, MLP, без регуляризації: збіжність і колапс", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "convergence_collapse_fmnist.png"), dpi=300)
plt.close(fig)


def plot_ratio(ax, items, title, ds="fmnist", arch="mlp"):
    for opt, lr, reg in items:
        d = get(R, opt, lr, reg, ds=ds, arch=arch)
        sh = read(d, "sharpness.csv") if d else None
        if sh is None or len(sh) < 2:
            continue  # розбіжні запуски мають лише початкову точку
        ratio = sh["sharpness"].values * lr / 2.0
        ax.plot(sh["step"], ratio, marker=".", ms=4, lw=1.2, label=label(opt, lr, reg))
    ax.axhline(1.0, color="black", ls="--", lw=1)
    ax.axhspan(0.9, 1.1, color="gray", alpha=0.15)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1e2)
    ax.set_xlabel("Крок оптимізатора")
    ax.set_ylabel("λH · η / 2  (відношення до 2/η)")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7.5, loc="lower right")


# 2. Еволюція sharpness відносно межі EoS
fig, ax = plt.subplots(figsize=(8.5, 5))
plot_ratio(ax, [("sgd", 0.01, "none"), ("sgd", 0.1, "none"), ("sgd", 0.5, "none"),
                ("sgd", 0.5, "aug"), ("sgdm", 0.1, "none"), ("adam", 0.03, "none")],
           "Fashion-MNIST, MLP: траєкторія λH відносно межі стабільності (сіра смуга – ±10 %)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "sharpness_evolution_fmnist.png"), dpi=300)
plt.close(fig)

# 3. Зсув межі під дією BatchNorm
fig, ax = plt.subplots(figsize=(8.5, 5))
plot_ratio(ax, [("sgd", 0.5, "none"), ("sgd", 0.5, "bn"), ("sgd", 1.0, "bn"),
                ("sgdm", 0.3, "none"), ("sgdm", 0.3, "bn")],
           "Fashion-MNIST, MLP: вплив BatchNorm на траєкторію λH")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "bn_shift_fmnist.png"), dpi=300)
plt.close(fig)

# 4. Розбіжність: втрата по кроках (потребує runs_traj з steps.csv)
div_items = [("sgd", 1.0, "none"), ("sgd", 0.1, "none")]
fig, ax = plt.subplots(figsize=(8.5, 4.8))
drawn = 0
for opt, lr, reg in div_items:
    d = get(T, opt, lr, reg)
    st = read(d, "steps.csv") if d else None
    if st is None:
        continue
    finite = st[np.isfinite(st.loss)]
    ax.plot(finite.step, finite.loss, lw=1.0, label=label(opt, lr, reg))
    bad = st[~np.isfinite(st.loss)]
    if len(bad):
        ax.axvline(bad.step.iloc[0], color="red", ls=":", lw=1.2)
        ax.text(bad.step.iloc[0], ax.get_ylim()[1] if drawn == 0 else 1, " розбіжність", color="red", fontsize=8)
    drawn += 1
if drawn:
    ax.set_yscale("log")
    ax.set_xlabel("Крок оптимізатора")
    ax.set_ylabel("Втрата на міні-батчі (log)")
    ax.set_title("Fashion-MNIST, MLP: втрата по кроках до розбіжності", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "divergence_steps.png"), dpi=300)
    print("divergence figure saved")
else:
    print("divergence figure skipped: немає runs_traj/ зі steps.csv")
plt.close(fig)


# ---- CIFAR-10, CNN ----
DS, ARCH = "cifar10", "cnn"


def conv_fig(items, fname, title):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for opt, lr, reg in items:
        d = get(R, opt, lr, reg, ds=DS, arch=ARCH)
        ep = read(d, "epochs.csv") if d else None
        if ep is None:
            continue
        ep = ep[ep.epoch > 0]
        if len(ep) == 0:
            continue
        a1.plot(ep.epoch, ep.val_loss, marker="o", ms=3, label=label(opt, lr, reg))
        a2.plot(ep.epoch, ep.val_acc, marker="o", ms=3, label=label(opt, lr, reg))
    a2.axhline(0.1, color="gray", ls=":", lw=1)
    a1.set_xlabel("Епоха"); a1.set_ylabel("Валідаційна втрата")
    a2.set_xlabel("Епоха"); a2.set_ylabel("Валідаційна точність")
    a1.set_title("Втрата"); a2.set_title("Точність")
    a2.legend(fontsize=8, loc="center right")
    for a in (a1, a2):
        a.grid(alpha=0.3)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=300)
    plt.close(fig)


conv_fig([("sgdm", 0.1, "none"), ("adam", 0.01, "none"), ("adam", 0.1, "bn"), ("sgdm", 0.3, "bn")],
         "convergence_collapse_cifar10.png", "CIFAR-10, CNN: збіжність, колапс і вплив BatchNorm")

fig, ax = plt.subplots(figsize=(8.5, 5))
plot_ratio(ax, [("sgdm", 0.03, "none"), ("sgdm", 0.1, "none"), ("adam", 0.1, "bn"),
                ("adam", 0.3, "bn"), ("sgdm", 0.3, "bn")],
           "CIFAR-10, CNN: траєкторія λH відносно межі стабільності (сіра смуга – ±10 %)",
           ds=DS, arch=ARCH)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "sharpness_evolution_cifar10.png"), dpi=300)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8.5, 5))
plot_ratio(ax, [("sgdm", 0.3, "none"), ("sgdm", 0.3, "bn"), ("adam", 0.01, "none"), ("adam", 0.01, "bn")],
           "CIFAR-10, CNN: вплив BatchNorm на траєкторію λH", ds=DS, arch=ARCH)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "bn_shift_cifar10.png"), dpi=300)
plt.close(fig)

print("готово ->", OUT)
