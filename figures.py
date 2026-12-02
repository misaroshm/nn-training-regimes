import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker
from matplotlib.patches import Patch

SRC = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join("results", "charts")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

OPT = {"sgd": "SGD", "sgdm": "SGD з моментом", "rmsprop": "RMSProp",
       "adagrad": "AdaGrad", "adam": "Adam", "adamw": "AdamW"}
ORDER = ["sgd", "sgdm", "rmsprop", "adagrad", "adam", "adamw"]
REG = {"none": "без регуляризації", "l2": "L2", "dropout": "проріджування",
       "bn": "пакетна нормалізація", "aug": "аугментація"}
REGIME = {"lazy": "лінивий", "EoS": "МС", "вище EoS": "вище МС", "проміжний": "проміжний",
          "колапс": "колапс", "розбіжність": "розбіжність"}
DS = {("fmnist", "mlp"): "Fashion-MNIST, MLP", ("cifar10", "cnn"): "CIFAR-10, CNN",
      ("cifar100", "cnn"): "CIFAR-100, CNN", ("fmnist", "cnn"): "Fashion-MNIST, CNN"}


def fmt(x):
    return f"{x:g}".replace(".", ",")


def lab(opt, lr, reg):
    return f"{OPT[opt]}, η = {fmt(lr)}, {REG[reg]}"


summ = pd.read_csv(os.path.join(SRC, "results", "summary.csv"))

# ---------- карти режимів ----------
norm = mcolors.TwoSlopeNorm(vmin=-2, vcenter=0, vmax=1)
for ds, arch, reg, fname in [("fmnist", "mlp", "none", "map_fmnist_mlp_none.png"),
                             ("fmnist", "mlp", "l2", "map_fmnist_mlp_l2.png"),
                             ("cifar10", "cnn", "none", "map_cifar10_cnn_none.png"),
                             ("cifar100", "cnn", "none", "map_cifar100_cnn_none.png"),
                             ("cifar100", "cnn", "l2", "map_cifar100_cnn_l2.png"),
                             ("cifar100", "cnn", "bn", "map_cifar100_cnn_bn.png"),
                             ("fmnist", "cnn", "none", "map_fmnist_cnn_none.png"),
                             ("fmnist", "cnn", "l2", "map_fmnist_cnn_l2.png"),
                             ("fmnist", "cnn", "bn", "map_fmnist_cnn_bn.png")]:
    g = summ[(summ.dataset == ds) & (summ.arch == arch) & (summ.reg == reg)]
    opts = [o for o in ORDER if o in set(g.opt)]
    med = g.pivot(index="opt", columns="lr", values="sharp_ratio_median").reindex(opts)
    rp = g.pivot(index="opt", columns="lr", values="regime_cell").reindex(opts)
    ag = g.pivot(index="opt", columns="lr", values="agree").reindex(opts)
    vals = med.values.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        logv = np.log10(vals)
    cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("lightgray")
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(med.columns) + 2.6), 0.62 * len(opts) + 2))
    im = ax.imshow(np.ma.masked_invalid(logv), aspect="auto", cmap=cmap, norm=norm)
    ax.set_xticks(range(len(med.columns))); ax.set_xticklabels([fmt(c) for c in med.columns])
    ax.set_yticks(range(len(opts))); ax.set_yticklabels([OPT[o] for o in opts])
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if np.isnan(v):
                ax.text(j, i, "розб.", ha="center", va="center", fontsize=8, color="dimgray"); continue
            s = f"{v:.2f}".replace(".", ",") + "\n" + REGIME.get(rp.values[i, j], rp.values[i, j])
            a = ag.values[i, j]
            if isinstance(a, str) and a:
                s += "\n" + a
            rgb = cmap(norm(logv[i, j]))[:3]
            lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            ax.text(j, i, s, ha="center", va="center", fontsize=8, color="white" if lum < 0.5 else "black")
    cb = fig.colorbar(im, ax=ax)
    cb.set_ticks([-2, -1, 0, 1]); cb.set_ticklabels(["0,01", "0,1", "1 (межа\nстабільності)", "10"])
    cb.set_label("λH / (2/η)")
    ax.set_xlabel("швидкість навчання η")
    ax.set_ylabel("оптимізатор")
    ax.set_title(f"{DS[(ds, arch)]}, {REG[reg]}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=200)
    plt.close(fig)

# ---------- траєкторії ----------
RUNS = os.path.join(SRC, "runs")


def run(opt, lr, reg, name):
    return pd.read_csv(os.path.join(RUNS, f"fmnist_mlp_{opt}_lr{lr:g}_{reg}_s0", name))


fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
for opt, lr, reg in [("sgd", 0.1, "none"), ("sgdm", 0.3, "none"), ("adam", 0.1, "none"), ("sgd", 0.5, "aug")]:
    ep = run(opt, lr, reg, "epochs.csv"); ep = ep[ep.epoch > 0]
    a1.plot(ep.epoch, ep.val_loss, marker="o", ms=3, label=lab(opt, lr, reg))
    a2.plot(ep.epoch, ep.val_acc, marker="o", ms=3, label=lab(opt, lr, reg))
a2.axhline(0.1, color="gray", ls=":", lw=1)
a2.text(0.3, 0.12, "рівень випадкового вгадування", color="gray", fontsize=8)
a1.set_xlabel("Епоха"); a1.set_ylabel("Валідаційна втрата")
a2.set_xlabel("Епоха"); a2.set_ylabel("Валідаційна точність")
a1.set_title("Втрата"); a2.set_title("Точність")
a2.legend(fontsize=8, loc="center right")
for a in (a1, a2):
    a.grid(alpha=0.3)
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, p: f"{x:.1f}".replace(".", ",")))
fig.suptitle("Fashion-MNIST, MLP: збіжність і колапс", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "convergence_collapse_fmnist.png"), dpi=300)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8.5, 5))
for opt, lr, reg in [("sgd", 0.5, "none"), ("sgd", 0.5, "bn"), ("sgd", 1.0, "bn"),
                     ("sgdm", 0.3, "none"), ("sgdm", 0.3, "bn")]:
    sh = run(opt, lr, reg, "sharpness.csv")
    ax.plot(sh["step"], sh["sharpness"].values * lr / 2.0, marker=".", ms=4, lw=1.2, label=lab(opt, lr, reg))
ax.axhline(1.0, color="black", ls="--", lw=1)
ax.axhspan(0.9, 1.1, color="gray", alpha=0.15)
ax.set_yscale("log"); ax.set_ylim(1e-3, 1e2)
ax.set_xlabel("Крок оптимізатора")
ax.set_ylabel("λH · η / 2  (відношення до 2/η)")
ax.set_title("Fashion-MNIST, MLP: вплив пакетної нормалізації на траєкторію λH", fontsize=10)
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=7.5, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "bn_shift_fmnist.png"), dpi=300)
plt.close(fig)

# ---------- розподіл режимів ----------
cats = ["lazy", "EoS", "проміжний", "вище EoS", "колапс", "розбіжність"]
cols = ["#2c7fb8", "#ffffb2", "#fdae61", "#d7191c", "#404040", "#bdbdbd"]
g = summ[(summ.dataset == "fmnist") & (summ.arch == "mlp")]
fig, ax = plt.subplots(figsize=(9, 4.8))
for k, o in enumerate(ORDER):
    s = g[g.opt == o].regime_cell.value_counts()
    n = s.sum(); left = 0.0
    for c, col in zip(cats, cols):
        w = s.get(c, 0) / n
        ax.barh(k, w, left=left, color=col, edgecolor="white", linewidth=0.5)
        left += w
ax.set_yticks(range(len(ORDER))); ax.set_yticklabels([OPT[o] for o in ORDER]); ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, p: f"{x:.1f}".replace(".", ",")))
ax.set_xlabel("Частка клітинок (η × регуляризація)")
ax.set_title("Fashion-MNIST, MLP: розподіл режимів для кожного оптимізатора")
ax.legend(handles=[Patch(color=c, label=REGIME[k]) for k, c in zip(cats, cols)],
          ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "regime_share_fmnist.png"), dpi=200)
plt.close(fig)
# ---------- точність залежно від η (рисунок 3.2) ----------
x = summ[(summ.dataset == "fmnist") & (summ.arch == "mlp") & (summ.reg == "none")]
STYLE = {"sgd": ("#1b9e77", "o", "-"), "sgdm": ("#d95f02", "s", "-"), "rmsprop": ("#7570b3", "^", "-"),
         "adagrad": ("#e7298a", "D", "-"), "adam": ("#333333", "o", "-"), "adamw": ("#999999", "x", "--")}
fig, ax = plt.subplots(figsize=(7.2, 4.3))
for o in ORDER:
    c, m, ls = STYLE[o]
    y = x[x.opt == o].sort_values("lr")
    ok, dv = y[y.val_acc_mean.notna()], y[y.val_acc_mean.isna()]
    name = OPT[o] + (" (збігається з Adam)" if o == "adamw" else "")
    ax.plot(ok.lr, ok.val_acc_mean, ls, color=c, marker=m, ms=8 if m == "x" else 6,
            mfc="none" if o == "adamw" else c, label=name, lw=1.6)
    for lr in dv.lr:
        ax.plot(lr, 0.02, marker="X", color=c, ms=10, ls="none")
ax.plot([], [], marker="X", color="dimgray", ms=9, ls="none", label="розбіжність")
ax.axhline(0.2, color="firebrick", ls=":", lw=1.2)
ax.text(0.00105, 0.215, "поріг колапсу (0,2)", color="firebrick", fontsize=8.5)
ax.axhline(0.1, color="gray", ls=":", lw=1)
ax.text(0.00105, 0.115, "випадкове вгадування (0,1)", color="gray", fontsize=8.5)
ax.set_xscale("log")
LR = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5, 1.0]
ax.set_xticks(LR); ax.set_xticklabels([fmt(v) for v in LR])
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f"{v:.1f}".replace(".", ",")))
ax.set_ylim(0, 0.95)
ax.set_xlabel("швидкість навчання η"); ax.set_ylabel("валідаційна точність (середнє за 3 зернами)")
ax.grid(alpha=0.3); ax.legend(fontsize=8.5, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "acc_vs_lr_fmnist.png"), dpi=300)
plt.close(fig)
# ---------- пакетна нормалізація на CNN (рисунок 3.5) ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
LR = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5, 1.0]
for ax, (ds, title, thr) in zip(axes, [("cifar10", "а) CIFAR-10", 0.2), ("cifar100", "б) CIFAR-100", 0.02)]):
    for o, c in [("sgdm", "#d95f02"), ("adam", "#333333")]:
        for reg, ls, mfc in [("none", "--", "white"), ("bn", "-", None)]:
            y = summ[(summ.dataset == ds) & (summ.arch == "cnn") & (summ.opt == o) & (summ.reg == reg)].sort_values("lr")
            ok, dv = y[y.val_acc_mean.notna()], y[y.val_acc_mean.isna()]
            ax.plot(ok.lr, ok.val_acc_mean, ls, color=c, marker="o", ms=5, mfc=mfc or c, lw=1.5,
                    label=f"{OPT[o]}, {'з пакетною нормалізацією' if reg == 'bn' else 'без регуляризації'}")
            for lr in dv.lr:
                ax.plot(lr, 0.01, marker="X", color=c, ms=9, ls="none")
            part = ok[ok.diverged > 0]
            ax.plot(part.lr, part.val_acc_mean, marker="o", ms=12, mfc="none", mec="firebrick", mew=1.3, ls="none")
    ax.axhline(thr, color="firebrick", ls=":", lw=1.2)
    ax.text(0.00105, thr + 0.012, f"поріг колапсу ({fmt(thr)})", color="firebrick", fontsize=8.5)
    ax.set_xscale("log"); ax.set_xticks(LR); ax.set_xticklabels([fmt(v) for v in LR])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f"{v:.1f}".replace(".", ",")))
    ax.set_xlabel("швидкість навчання η"); ax.set_title(title, fontsize=10); ax.grid(alpha=0.3)
axes[0].set_ylabel("валідаційна точність (середнє за 2 зернами)")
axes[0].set_ylim(0, 0.8)
axes[0].plot([], [], marker="X", color="dimgray", ms=9, ls="none", label="розбіжність")
axes[0].plot([], [], marker="o", ms=10, mfc="none", mec="firebrick", mew=1.3, ls="none", label="один із двох запусків розбігся")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, loc="lower center", fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(os.path.join(OUT, "bn_shift_cnn.png"), dpi=300)
plt.close(fig)
print("ok", sorted(os.listdir(OUT)))
