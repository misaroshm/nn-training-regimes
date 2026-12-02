"""Збирає результати з runs/*/ і будує таблиці та карти режимів.

Правила класифікації (зафіксовані до початку запусків):
  diverged  : навчання зупинено через нескінченну або NaN втрату
  колапс    : фінальна валідаційна точність нижча за подвоєний рівень випадкового вгадування
              (0,2 для 10 класів, 0,02 для 100 класів CIFAR-100)
  EoS       : медіана λH у останній третині траєкторії в межах ±10% від 2/η
  lazy      : медіана λH у тій самій частині < 0.5 · 2/η
  вище EoS  : медіана λH > 1,10 · 2/η (мережа навчається, але sharpness вище порога)
  проміжний : решта випадків

Агрегація по насіннях (одна клітинка = одна комбінація оптимізатор × η × регуляризація):
  число в клітинці   = медіана по запусках, що не розбіглися, відношення λH·η/2
  категорія клітинки = класифікація цієї медіани (колапс, якщо колапсувала більшість запусків)
  "k/n згодні"       = скільки запусків мають ту саму категорію; показується, якщо не всі.
де λH – найбільше власне значення гессіана, η – швидкість навчання.
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

RUNS = sys.argv[1] if len(sys.argv) > 1 else "runs"
OUT = "results"
os.makedirs(OUT, exist_ok=True)


N_CLASSES = {"fmnist": 10, "cifar10": 10, "cifar100": 100}


def classify(sharp_vals, lr, val_acc, n_cls=10):
    """Категорія окремого запуску. Поріг колапсу = 2 / кількість класів."""
    if val_acc < 2.0 / n_cls:
        return "колапс"
    if len(sharp_vals) == 0:
        return "невизначено"
    tail = sharp_vals[int(2 * len(sharp_vals) / 3):]
    return classify_ratio(np.median(tail) * lr / 2.0)


def classify_ratio(ratio):
    """Категорія за відношенням λH / (2/η), для клітинки або запуску."""
    if abs(ratio - 1.0) <= 0.10:
        return "EoS"
    if ratio < 0.5:
        return "lazy"
    if ratio > 1.10:
        return "вище EoS"
    return "проміжний"


rows = []
for d in sorted(glob.glob(os.path.join(RUNS, "*"))):
    try:
        meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
        ep = pd.read_csv(os.path.join(d, "epochs.csv"))
        sh = pd.read_csv(os.path.join(d, "sharpness.csv"))
    except FileNotFoundError:
        continue  # незавершений запуск пропускаємо і фіксуємо в журналі
    a, status = meta["args"], meta["status"]
    sv = sh["sharpness"].values
    ratio_tail = np.median(sv[int(2 * len(sv) / 3):]) * a["lr"] / 2.0 if len(sv) else np.nan
    rows.append(dict(dataset=a["dataset"], arch=a["arch"], opt=a["opt"], lr=a["lr"], reg=a["reg"],
                     seed=a["seed"], status=status,
                     val_acc=ep["val_acc"].iloc[-1] if status == "ok" else np.nan,
                     test_acc=meta.get("test_acc"),
                     sharp_ratio=ratio_tail if status == "ok" else np.nan,
                     regime="розбіжність" if status == "diverged" else classify(sv, a["lr"], ep["val_acc"].iloc[-1], N_CLASSES[a["dataset"]])))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "all_runs.csv"), index=False, encoding="utf-8-sig")

keys = ["dataset", "arch", "opt", "lr", "reg"]
summ_rows = []
for key, g in df.groupby(keys):
    ok = g[g["status"] == "ok"]
    n, n_ok = len(g), len(ok)
    r = dict(zip(keys, key))
    r["n"] = n
    r["n_ok"] = n_ok
    r["diverged"] = n - n_ok
    r["val_acc_mean"] = ok["val_acc"].mean() if n_ok else np.nan
    r["val_acc_std"] = ok["val_acc"].std() if n_ok > 1 else np.nan
    if n_ok == 0:
        regime, med, agree = "розбіжність", np.nan, ""
    else:
        med = ok["sharp_ratio"].median()
        if (ok["regime"] == "колапс").sum() >= n_ok / 2:
            regime = "колапс"
        else:
            regime = classify_ratio(med)
        k = int((ok["regime"] == regime).sum())
        agree = f"{k}/{n_ok} згодні" if k < n_ok else ""
    r["sharp_ratio_median"] = med
    r["sharp_ratio_mean"] = ok["sharp_ratio"].mean() if n_ok else np.nan
    r["regime_cell"] = regime
    r["agree"] = agree
    summ_rows.append(r)

summ = pd.DataFrame(summ_rows)
summ.to_csv(os.path.join(OUT, "summary.csv"), index=False, encoding="utf-8-sig")

# Карта: log10(λH/(2/η)) з центром у 1 (білий = межа EoS). Сірі клітинки – розбіжність.
norm = mcolors.TwoSlopeNorm(vmin=-2, vcenter=0, vmax=1)
for (ds, arch, reg), g in summ.groupby(["dataset", "arch", "reg"]):
    med = g.pivot(index="opt", columns="lr", values="sharp_ratio_median")
    reg_p = g.pivot(index="opt", columns="lr", values="regime_cell")
    agr = g.pivot(index="opt", columns="lr", values="agree")
    vals = med.values.astype(float)
    logv = np.log10(vals)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("lightgray")
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(med.columns) + 2), 0.6 * len(med.index) + 2))
    im = ax.imshow(np.ma.masked_invalid(logv), aspect="auto", cmap=cmap, norm=norm)
    ax.set_xticks(range(len(med.columns)))
    ax.set_xticklabels([f"{c:g}" for c in med.columns])
    ax.set_yticks(range(len(med.index)))
    ax.set_yticklabels(list(med.index))
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if np.isnan(v):
                ax.text(j, i, "розб.", ha="center", va="center", fontsize=8, color="dimgray")
                continue
            label = f"{v:.2f}\n{reg_p.values[i, j]}"
            if isinstance(agr.values[i, j], str) and agr.values[i, j]:
                label += f"\n{agr.values[i, j]}"
            rgb = cmap(norm(logv[i, j]))[:3]
            lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            ax.text(j, i, label, ha="center", va="center", fontsize=8,
                    color="white" if lum < 0.5 else "black")
    cb = fig.colorbar(im, ax=ax)
    cb.set_ticks([-2, -1, 0, 1])
    cb.set_ticklabels(["0,01", "0,1", "1 (межа EoS)", "10"])
    cb.set_label("λH / (2/η)")
    ax.set_xlabel("η (learning rate)")
    ax.set_ylabel("оптимізатор")
    ax.set_title(f"{ds}, {arch}, регуляризація: {reg}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"map_{ds}_{arch}_{reg}.png"), dpi=200)
    plt.close(fig)

print(f"запусків зчитано: {len(df)}; таблиці та карти -> {OUT}/")
