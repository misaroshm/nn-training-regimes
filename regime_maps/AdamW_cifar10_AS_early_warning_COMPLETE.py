# -*- coding: utf-8 -*-
"""
AdamW + CIFAR-10: карти режимів і нормований просторовий аналіз корекцій ваг.

Додано нормовані безрозмірні показники:
    A_i(t) = [x_i(t)^2 + x_{i+1}(t)^2] / [2 <x^2(t)>_layer + eps]
             — нормована амплітуда корекцій пари; A_i=1 для однорідного шару.
    S_i(t) = |x_{i+1}(t)-x_i(t)| / [x_{i+1}(t)+x_i(t)+eps]
             — локальний коефіцієнт втрати синхронізації, 0 <= S_i <= 1.
    S(t)   = RMS_i S_i(t)
             — глобальний Spatial Synchronization Coefficient (SSC) шару.

Додатково:
    X_i^norm(t) = x_i(t) / [RMS_j x_j(t)+eps]
             — нормована корекція окремого нейрона.

Для кожної точки (beta1,beta2) зберігаються часові профілі X_norm, A_i, S_i, S.
Будуються:
  1) початкова карта режимів;
  2) 3D-поверхня max A_i(beta1,beta2);
  3) 3D-поверхня mean S(beta1,beta2);
  4) 3D-поверхня max S_i(beta1,beta2);
  5) 3D-поверхня std A_i(beta1,beta2);
  6) профілі A_i(i,beta2) для фіксованих beta1;
  7) профілі S_i(i,beta2) для фіксованих beta1;
  8) профілі X_i^norm(i,beta2) для фіксованих beta1.
  9) повні 4D-поля A_i(i,beta1,beta2) та S_i(i,beta1,beta2):
     координати задаються (i,beta1,beta2), значення поля задається кольором,
     а загальна прозорість усіх точок регулюється параметром FIELD_POINT_ALPHA.

Увага: крок 0.001 для beta1 і beta2 дає 1 000 000 навчань для кожного класу,
що практично дуже дорого. Для тесту рекомендовано STEP=0.05 або 0.02.
"""

import sys
import tarfile
import pickle
import urllib.request
from pathlib import Path
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# ===================== ПАРАМЕТРИ =====================
HIDDEN_SIZE       = 50
NUM_HIDDEN        = 1
ACT               = "sigmoid"
N_PER_CLASS       = 40
BATCH_SIZE        = 64

EPOCHS_PER_POINT  = 5
ALPHA             = 0.3
WEIGHT_DECAY      = 0.01

# Для швидкого тесту: STEP=0.05. Для точнішої карти: 0.02 або 0.01.
BETA1_START, BETA1_STOP, BETA1_STEP = 0.0, 1.0, 0.002
BETA2_START, BETA2_STOP, BETA2_STEP = 0.0, 1.0, 0.002

E_THRESHOLD_E     = 0.1
CUTOFF_X_ABS      = 150.0

# Який прихований шар аналізувати (1..NUM_HIDDEN)
LAYER_TO_ANALYZE  = 1

# Для яких beta1 будувати детальні профілі d_i(i,beta2), h_i(i,beta2), X_i(i,beta2)
FIXED_BETA1_VALUES = [0.1, 0.5, 0.9]

# Якщо True — зберігати повні часові профілі кожної точки у NPZ.
# Для дуже густої сітки це створює багато файлів.
SAVE_TIME_PROFILES = False

# Повні поля A_i(i,beta1,beta2), S_i(i,beta1,beta2)
SAVE_FULL_FIELDS = True
SAVE_EACH_PAIR_SURFACE = True   # 27 поверхонь A_i + 27 поверхонь S_i для HIDDEN_SIZE=28
VOLUME_SCATTER_STRIDE_B1 = 1    # збільшити до 2-3 для густої сітки
VOLUME_SCATTER_STRIDE_B2 = 1
VOLUME_SCATTER_STRIDE_I = 1
VOLUME_MARKER_SIZE = 18

# Налаштування повного 4D-поля:
# значення F кодується кольором, а прозорість усіх точок задається тут.
# Рекомендований діапазон FIELD_POINT_ALPHA: 0.03...0.35.
FIELD_POINT_ALPHA = 0.005
FIELD_COLORMAP = "turbo"       # також: viridis, plasma, inferno, jet
FIELD_VALUE_TRANSFORM = "auto" # auto, linear або log
FIELD_COLOR_PERCENTILES = (1.0, 99.0)

RUNS_DIR = Path("AdamW_runs_dynmaps_corr_3D_norm_SSC_color_transp_FPAl_0.005_ALPHA_0.3_EPOCHS_5_HIDDEN_SIZE_50_BETA1,2_STEP_0.002_EARLY_WARNING")
RUNS_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR  = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)
CIFAR_TAR = DATA_DIR / "cifar-10-python.tar.gz"
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"

TARGET_DIMS = [32, 256, 2048]

# ===================== CIFAR-10 =====================
def download_cifar10():
    if CIFAR_TAR.exists():
        return
    print(f"[CIFAR-10] Завантажую {CIFAR_URL} ...")
    try:
        urllib.request.urlretrieve(CIFAR_URL, CIFAR_TAR)
        print(f"[CIFAR-10] Збережено до {CIFAR_TAR}")
    except Exception as e:
        print(f"[CIFAR-10] Не вдалося завантажити: {e}")
        print("Покладіть cifar-10-python.tar.gz у папку data/ і перезапустіть.")
        sys.exit(1)


def load_cifar10_numpy():
    download_cifar10()
    with tarfile.open(CIFAR_TAR, "r:gz") as tar:
        members = tar.getmembers()
        train_batches = [m for m in members if "data_batch_" in m.name]
        x_list, y_list = [], []
        for m in sorted(train_batches, key=lambda z: z.name):
            with tar.extractfile(m) as f:
                batch = pickle.load(f, encoding="latin1")
            data = batch["data"]
            labels = batch.get("labels", batch.get("fine_labels"))
            data = data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
            x_list.append(data)
            y_list.extend(labels)
        return np.concatenate(x_list, axis=0).astype(np.uint8), np.asarray(y_list, dtype=np.int32)


def to_gray_flat(x):
    x = x.astype("float32") / 255.0
    gray = 0.2989 * x[..., 0] + 0.5870 * x[..., 1] + 0.1140 * x[..., 2]
    return gray.reshape((gray.shape[0], -1))


def change_input_dim(X, target_dim, seed=123):
    X = X.astype(np.float32)
    orig_dim = X.shape[1]
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, 1.0 / np.sqrt(orig_dim), size=(orig_dim, target_dim)).astype(np.float32)
    return X @ W


def build_binary_task(j, X_by_class, N_pos, seed=123):
    rng = np.random.default_rng(seed + j)
    X_pos = X_by_class[j][:N_pos]
    y_pos = np.ones((len(X_pos), 1), dtype=np.float32)
    neg_pool = np.vstack([X_by_class[k] for k in range(10) if k != j])
    idx_neg = rng.choice(len(neg_pool), size=len(X_pos), replace=False)
    X_neg = neg_pool[idx_neg].astype(np.float32)
    y_neg = np.zeros((len(X_neg), 1), dtype=np.float32)
    X = np.vstack([X_pos, X_neg])
    y = np.vstack([y_pos, y_neg])
    idx = rng.permutation(len(X))
    return X[idx], y[idx]

# ===================== МЕРЕЖА =====================
def activation(x, kind="sigmoid"):
    if kind == "sigmoid":
        x = np.clip(x, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-x))
    if kind == "tanh":
        return np.tanh(x)
    raise ValueError("Unknown activation")


def d_activation(y, kind="sigmoid"):
    if kind == "sigmoid":
        return y * (1.0 - y)
    if kind == "tanh":
        return 1.0 - y ** 2
    raise ValueError("Unknown activation")


def init_mlp(input_dim, hidden_size, num_hidden, output_dim=1, seed=1):
    rng = np.random.default_rng(seed)
    Ws, bs = [], []
    prev = input_dim
    for _ in range(num_hidden):
        Ws.append(rng.normal(0, 0.05, size=(prev, hidden_size)).astype(np.float32))
        bs.append(np.zeros((1, hidden_size), dtype=np.float32))
        prev = hidden_size
    Ws.append(rng.normal(0, 0.05, size=(prev, output_dim)).astype(np.float32))
    bs.append(np.zeros((1, output_dim), dtype=np.float32))
    return Ws, bs


def forward_pass(x, Ws, bs, act=ACT):
    layers = [x]
    preacts = []
    for i in range(len(Ws) - 1):
        z = layers[-1] @ Ws[i] + bs[i]
        preacts.append(z)
        layers.append(activation(z, kind=act))
    z = layers[-1] @ Ws[-1] + bs[-1]
    preacts.append(z)
    layers.append(activation(z, kind="sigmoid"))
    return layers, preacts


def backward_pass(layers, preacts, y_true, Ws, act=ACT):
    L = len(Ws)
    y_pred = layers[-1]
    mse = float(np.mean((y_pred - y_true) ** 2))

    deltas = [None] * L
    deltas[-1] = (y_pred - y_true) * y_pred * (1.0 - y_pred)

    for i in range(L - 2, -1, -1):
        deltas[i] = (deltas[i + 1] @ Ws[i + 1].T) * d_activation(layers[i + 1], kind=act)

    dWs, dbs = [], []
    for i in range(L):
        dWs.append(layers[i].T @ deltas[i])
        dbs.append(np.sum(deltas[i], axis=0, keepdims=True))
    return dWs, dbs, deltas, mse

# ===================== ADAMW =====================
class AdamWState:
    def __init__(self, Ws, bs):
        self.mW = [np.zeros_like(W) for W in Ws]
        self.vW = [np.zeros_like(W) for W in Ws]
        self.mb = [np.zeros_like(b) for b in bs]
        self.vb = [np.zeros_like(b) for b in bs]
        self.t = 0


def adamw_step_return_updates(
    Ws, bs, dWs, dbs, st, lr, beta1, beta2, weight_decay=1e-2, eps=1e-8
):
    """
    AdamW optimizer:
        m_t = beta1*m_(t-1)+(1-beta1)*g_t
        v_t = beta2*v_(t-1)+(1-beta2)*g_t^2

        W <- W - lr*m_hat/(sqrt(v_hat)+eps) - lr*weight_decay*W

    Decoupled weight decay is applied separately from the adaptive update.
    """
    st.t += 1
    updW, updb = [], []

    for i in range(len(Ws)):
        st.mW[i] = beta1 * st.mW[i] + (1.0-beta1) * dWs[i]
        st.vW[i] = beta2 * st.vW[i] + (1.0-beta2) * (dWs[i] ** 2)

        mW_hat = st.mW[i] / max(1.0-beta1**st.t, 1e-16)
        vW_hat = st.vW[i] / max(1.0-beta2**st.t, 1e-16)

        adaptive_step = lr * mW_hat / (np.sqrt(vW_hat)+eps)

        decay_step = lr * weight_decay * Ws[i]
        stepW = adaptive_step + decay_step

        Ws[i] -= stepW
        updW.append(stepW.copy())

        st.mb[i] = beta1 * st.mb[i] + (1.0-beta1) * dbs[i]
        st.vb[i] = beta2 * st.vb[i] + (1.0-beta2) * (dbs[i] ** 2)

        mb_hat = st.mb[i] / max(1.0-beta1**st.t, 1e-16)
        vb_hat = st.vb[i] / max(1.0-beta2**st.t, 1e-16)

        stepb = lr * mb_hat / (np.sqrt(vb_hat)+eps)

        bs[i] -= stepb
        updb.append(stepb.copy())

    return updW, updb

# ===================== НОРМОВАНІ ПОКАЗНИКИ A_i, S_i, S =====================
def normalized_pair_observables(x_vec, eps=1e-12):
    """
    x_vec[j] — норма фактичної корекції ваг j-го нейрона на одному кроці.

    A_i = (x_i^2 + x_{i+1}^2)/(2*mean_j(x_j^2)+eps).
          A_i=1 для ідеально однорідного шару.
    S_i = |x_{i+1}-x_i|/(x_{i+1}+x_i+eps), 0<=S_i<=1.
    S   = RMS_i(S_i) — глобальна втрата просторової синхронізації.
    Xn  = x_i/(RMS_j(x_j)+eps) — нормований профіль нейронів.
    """
    x_vec = np.asarray(x_vec, dtype=np.float64).ravel()
    if x_vec.size < 2:
        return np.empty(0), np.empty(0), np.nan, np.empty_like(x_vec)

    layer_rms = float(np.sqrt(np.mean(x_vec ** 2)))
    x_norm = x_vec / (layer_rms + eps)

    mean_sq = float(np.mean(x_vec ** 2))
    A = (x_vec[:-1] ** 2 + x_vec[1:] ** 2) / (2.0 * mean_sq + eps)

    S_local = np.abs(x_vec[1:] - x_vec[:-1]) / (x_vec[1:] + x_vec[:-1] + eps)
    S_local = np.clip(S_local, 0.0, 1.0)
    S_global = float(np.sqrt(np.mean(S_local ** 2)))
    return A, S_local, S_global, x_norm


def color_by_D(X, e, cutoff=150.0, ref_idx=14,
               compare_idxs=(13,12,11,10,9,8,7,6,5,4,3,2,1,0),
               palette=("red","orange","yellow","green","cyan","blue","violet",
                        "#000080","#9370DB","#9932CC","#DDA0DD","#C71585","#191970","#DB7093"),
               default_color="white", overflow_color="black"):
    X = np.asarray(X).ravel()
    if X.size >= 2 and np.any(np.abs(X[1:]) > cutoff):
        return overflow_color
    if X.size < 2:
        return default_color
    D = X[1:] ** 2 + X[:-1] ** 2
    if not (0 <= ref_idx < D.size):
        return default_color
    Dref = D[ref_idx]
    for idx, color in zip(compare_idxs, palette):
        if 0 <= idx < D.size and abs(Dref - D[idx]) < e:
            return color
    return default_color

# ===================== НАВЧАННЯ ОДНІЄЇ ТОЧКИ =====================
def train_and_get_normalized_dynamics(
    X, y, *, input_dim, hidden_size, num_hidden, epochs, batch_size,
    alpha, beta1, beta2, layer_to_analyze=1, act=ACT, seed=1
):
    """
    Повертає фінальний MSE та повну часову динаміку:
      x_history[t,j]      — абсолютна норма кроку AdamWW;
      x_norm_history[t,j] — нормований профіль корекцій;
      A_history[t,i]      — нормована амплітуда пари;
      S_local_history[t,i]— локальний дисбаланс/втрата синхронізації;
      S_history[t]        — глобальний SSC шару.
    """
    Ws, bs = init_mlp(input_dim, hidden_size, num_hidden, output_dim=1, seed=seed)
    opt = AdamWState(Ws, bs)
    layer_idx = layer_to_analyze - 1
    if not (0 <= layer_idx < num_hidden):
        raise ValueError(f"layer_to_analyze має бути в [1..{num_hidden}]")

    rng = np.random.default_rng(seed + 100)
    x_hist, x_norm_hist, A_hist, S_local_hist, S_hist = [], [], [], [], []
    loss_hist, grad_norm_hist, update_norm_hist = [], [], []
    layer_grad_norm_hist, layer_update_norm_hist = [], []
    N = len(X)

    for _ in range(epochs):
        idx = rng.permutation(N)
        Xb, yb = X[idx], y[idx]
        for start in range(0, N, batch_size):
            xb = Xb[start:start + batch_size]
            ytrue = yb[start:start + batch_size]
            layers, preacts = forward_pass(xb, Ws, bs, act=act)
            dWs, dbs, _, batch_mse = backward_pass(layers, preacts, ytrue, Ws, act=act)
            scale = max(1, len(xb))
            dWs = [dW / scale for dW in dWs]
            dbs = [db / scale for db in dbs]
            grad_norm = float(np.sqrt(sum(np.sum(g.astype(np.float64)**2) for g in dWs)))
            layer_grad_norm = float(np.linalg.norm(dWs[layer_idx]))

            updW, _ = adamw_step_return_updates(
                Ws, bs, dWs, dbs, opt, lr=alpha, beta1=beta1, beta2=beta2, weight_decay=WEIGHT_DECAY
            )
            upd = updW[layer_idx]
            x_vec_t = np.linalg.norm(upd, axis=0)
            update_norm = float(np.sqrt(sum(np.sum(u.astype(np.float64)**2) for u in updW)))
            layer_update_norm = float(np.linalg.norm(upd))
            A_t, S_local_t, S_t, x_norm_t = normalized_pair_observables(x_vec_t)

            x_hist.append(x_vec_t)
            x_norm_hist.append(x_norm_t)
            A_hist.append(A_t)
            S_local_hist.append(S_local_t)
            S_hist.append(S_t)
            loss_hist.append(float(batch_mse))
            grad_norm_hist.append(grad_norm)
            update_norm_hist.append(update_norm)
            layer_grad_norm_hist.append(layer_grad_norm)
            layer_update_norm_hist.append(layer_update_norm)

    x_hist = np.asarray(x_hist, dtype=np.float64)
    x_norm_hist = np.asarray(x_norm_hist, dtype=np.float64)
    A_hist = np.asarray(A_hist, dtype=np.float64)
    S_local_hist = np.asarray(S_local_hist, dtype=np.float64)
    S_hist = np.asarray(S_hist, dtype=np.float64)

    # RMS-корекція кожного нейрона по часу — для старої карти режимів
    X_rms = np.sqrt(np.mean(x_hist ** 2, axis=0)) if len(x_hist) else np.zeros(hidden_size)

    layers_full, preacts_full = forward_pass(X, Ws, bs, act=act)
    _, _, _, mse_full = backward_pass(layers_full, preacts_full, y, Ws, act=act)
    y_pred_full = layers_full[-1]
    accuracy_full = float(np.mean((y_pred_full >= 0.5) == (y >= 0.5)))

    loss_hist = np.asarray(loss_hist, dtype=np.float64)
    grad_norm_hist = np.asarray(grad_norm_hist, dtype=np.float64)
    update_norm_hist = np.asarray(update_norm_hist, dtype=np.float64)
    layer_grad_norm_hist = np.asarray(layer_grad_norm_hist, dtype=np.float64)
    layer_update_norm_hist = np.asarray(layer_update_norm_hist, dtype=np.float64)
    total_steps = int(len(S_hist))
    early_fraction = 0.30
    early_steps = max(1, int(np.ceil(early_fraction * total_steps)))
    es = slice(0, early_steps)
    early_A_values = A_hist[es].reshape(-1) if A_hist.size else np.asarray([], dtype=float)
    early_S_values = S_hist[es] if S_hist.size else np.asarray([], dtype=float)

    def _mean(a): return float(np.mean(a)) if np.asarray(a).size else np.nan
    def _std(a): return float(np.std(a)) if np.asarray(a).size else np.nan
    def _max(a): return float(np.max(a)) if np.asarray(a).size else np.nan
    def _last(a): return float(a[-1]) if np.asarray(a).size else np.nan
    def _var(a): return float(np.var(a)) if np.asarray(a).size else np.nan
    def _cv(a):
        a=np.asarray(a,dtype=float)
        return float(np.std(a)/(abs(np.mean(a))+1e-12)) if a.size else np.nan

    return {
        "mse": mse_full,
        "loss_final": float(mse_full), "accuracy_final": accuracy_full,
        "gradient_norm_mean": _mean(grad_norm_hist), "gradient_norm_final": _last(grad_norm_hist),
        "update_norm_mean": _mean(update_norm_hist), "update_norm_final": _last(update_norm_hist),
        "layer_gradient_norm_mean": _mean(layer_grad_norm_hist),
        "layer_update_norm_mean": _mean(layer_update_norm_hist),
        "early_fraction": early_fraction, "total_steps": total_steps, "early_steps": early_steps,
        "early_loss": _mean(loss_hist[es]), "early_gradient_norm": _mean(grad_norm_hist[es]),
        "early_update_norm": _mean(update_norm_hist[es]),
        "early_layer_gradient_norm": _mean(layer_grad_norm_hist[es]),
        "early_layer_update_norm": _mean(layer_update_norm_hist[es]),
        "early_A": _mean(early_A_values), "early_A_std": _std(early_A_values),
        "early_A_max": _max(early_A_values), "early_S": _mean(early_S_values),
        "early_S_std": _std(early_S_values),
        "update_variance": _var(update_norm_hist), "update_CV": _cv(update_norm_hist),
        "early_update_variance": _var(update_norm_hist[es]), "early_update_CV": _cv(update_norm_hist[es]),
        "X_rms": X_rms,
        "x_history": x_hist,
        "x_norm_history": x_norm_hist,
        "A_history": A_hist,
        "S_local_history": S_local_hist,
        "S_history": S_hist,
        "A_profile_mean": np.mean(A_hist, axis=0),
        "S_local_profile_mean": np.mean(S_local_hist, axis=0),
        "x_norm_profile_mean": np.mean(x_norm_hist, axis=0),
        "A_mean": float(np.mean(A_hist)),
        "A_max": float(np.max(A_hist)),
        "A_std": float(np.std(A_hist)),
        "S_local_mean": float(np.mean(S_local_hist)),
        "S_local_max": float(np.max(S_local_hist)),
        "S_mean": float(np.mean(S_hist)),
        "S_final": float(S_hist[-1]),
    }

# ===================== ВІЗУАЛІЗАЦІЯ =====================
def timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_surface(B2, B1, Z, title, zlabel, path):
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(B2, B1, Z, cmap="viridis", linewidth=0, antialiased=True)
    ax.set_xlabel(r"$\beta_2$")
    ax.set_ylabel(r"$\beta_1$")
    ax.set_zlabel(zlabel)
    ax.set_title(title)
    fig.colorbar(surf, ax=ax, shrink=0.65, pad=0.1)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)


def save_profile_surface(beta2_vals, profiles, title, zlabel, path):
    """profiles: shape (len(beta2), n_pairs_or_neurons)."""
    profiles = np.asarray(profiles, dtype=np.float64)
    indices = np.arange(profiles.shape[1])
    I, B2 = np.meshgrid(indices, beta2_vals)
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(I, B2, profiles, cmap="viridis", linewidth=0, antialiased=True)
    ax.set_xlabel("Pair/neuron index i")
    ax.set_ylabel(r"$\beta_2$")
    ax.set_zlabel(zlabel)
    ax.set_title(title)
    fig.colorbar(surf, ax=ax, shrink=0.65, pad=0.1)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)



def save_scalar_field_scatter(
    pair_indices, beta1_vals, beta2_vals, field, title, cbar_label, path,
    stride_i=1, stride_b1=1, stride_b2=1, marker_size=18,
    point_alpha=0.10, cmap_name="turbo",
    lower_percentile=1.0, upper_percentile=99.0,
    value_transform="auto",
):
    """
    Візуалізація повного 4-вимірного поля F(i,beta1,beta2).

    Координати точки:
        X = номер пари сусідніх нейронів i;
        Y = beta1;
        Z = beta2.

    Значення F кодується КОЛЬОРОМ. Прозорість усіх точок є сталою і
    регулюється параметром point_alpha:
        point_alpha -> 0  : майже прозорі точки;
        point_alpha -> 1  : непрозорі точки.

    Для A_i може автоматично застосовуватися log1p лише під час
    побудови кольорової шкали. Початкові числові дані не змінюються.

    field shape = (n_beta1, n_beta2, n_pairs).
    """
    from matplotlib import cm, colors

    field = np.asarray(field, dtype=np.float64)
    expected = (len(beta1_vals), len(beta2_vals), len(pair_indices))
    if field.shape != expected:
        raise ValueError(f"Unexpected field shape {field.shape}; expected {expected}")

    if not (0.0 < point_alpha <= 1.0):
        raise ValueError("point_alpha must lie in (0, 1]")

    ii = np.arange(0, len(pair_indices), max(1, stride_i))
    ib1 = np.arange(0, len(beta1_vals), max(1, stride_b1))
    ib2 = np.arange(0, len(beta2_vals), max(1, stride_b2))

    B1g, B2g, Ig = np.meshgrid(
        beta1_vals[ib1], beta2_vals[ib2], pair_indices[ii], indexing="ij"
    )
    values = field[np.ix_(ib1, ib2, ii)]
    mask = np.isfinite(values)
    if not np.any(mask):
        print(f"[WARN] No finite values for {path}")
        return

    x = Ig[mask].ravel()
    y = B1g[mask].ravel()
    z = B2g[mask].ravel()
    raw = values[mask].ravel()

    finite_nonnegative = raw[np.isfinite(raw) & (raw >= 0)]
    if value_transform == "auto":
        q05 = float(np.nanpercentile(finite_nonnegative, 5)) if finite_nonnegative.size else 0.0
        q95 = float(np.nanpercentile(finite_nonnegative, 95)) if finite_nonnegative.size else 1.0
        use_log = (q95 / max(q05, 1e-12) > 20.0) or ("A_i" in title) or ("amplitude" in title.lower())
    elif value_transform == "log":
        use_log = True
    elif value_transform == "linear":
        use_log = False
    else:
        raise ValueError("value_transform must be 'auto', 'linear', or 'log'")

    display_values = np.log1p(np.maximum(raw, 0.0)) if use_log else raw.copy()
    lo = float(np.nanpercentile(display_values, lower_percentile))
    hi = float(np.nanpercentile(display_values, upper_percentile))
    if not np.isfinite(lo):
        lo = float(np.nanmin(display_values))
    if not np.isfinite(hi):
        hi = float(np.nanmax(display_values))
    if hi <= lo:
        hi = lo + 1e-12

    norm = colors.Normalize(vmin=lo, vmax=hi, clip=True)
    cmap = cm.get_cmap(cmap_name)
    rgba = cmap(norm(display_values))
    rgba[:, 3] = point_alpha

    # Малі значення малюємо першими, великі останні, щоб піки не губилися.
    order = np.argsort(display_values)
    x, y, z = x[order], y[order], z[order]
    rgba = rgba[order]

    fig = plt.figure(figsize=(12.2, 8.4))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(
        x, y, z,
        c=rgba,
        s=marker_size,
        marker="o",
        linewidths=0,
        depthshade=False,
        edgecolors="none",
    )

    ax.set_xlabel("Adjacent-neuron pair index i")
    ax.set_ylabel(r"$\beta_1$")
    ax.set_zlabel(r"$\beta_2$")
    ax.set_title(title + "\n(color = field value; constant adjustable point transparency)")
    ax.view_init(elev=24, azim=-58)

    # Звичайна кольорова шкала. Для log1p підписуємо її у вихідних одиницях.
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.68, pad=0.10)
    cbar.set_label(cbar_label)
    if use_log:
        raw_lo = max(0.0, float(np.expm1(lo)))
        raw_hi = max(raw_lo, float(np.expm1(hi)))
        raw_ticks = np.linspace(raw_lo, raw_hi, 6)
        cbar.set_ticks(np.log1p(raw_ticks))
        cbar.set_ticklabels([f"{v:.3g}" for v in raw_ticks])

    scale_note = "log1p color scale" if use_log else "linear color scale"
    fig.text(
        0.105, 0.035,
        f"Color limits: {lower_percentile:g}–{upper_percentile:g} percentiles; "
        f"{scale_note}; point alpha={point_alpha:.3f}; colormap={cmap_name}",
        fontsize=9,
    )

    plt.subplots_adjust(left=0.04, right=0.88, bottom=0.08, top=0.91)
    plt.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)

def save_all_pair_surfaces(beta1_vals, beta2_vals, field, field_name, zlabel, out_dir, prefix, cls, target_dim, ts):
    """Для кожної пари i будує повну поверхню F_i(beta1,beta2)."""
    pair_dir = out_dir / f"{prefix}_{field_name}_pair_surfaces_class{cls}_d{target_dim}_{ts}"
    pair_dir.mkdir(parents=True, exist_ok=True)
    B2, B1 = np.meshgrid(beta2_vals, beta1_vals)
    for pair_i in range(field.shape[2]):
        save_surface(
            B2, B1, field[:, :, pair_i],
            f"{field_name}_{pair_i}(beta1,beta2), pair ({pair_i},{pair_i+1}), class {cls}, d={target_dim}",
            zlabel,
            pair_dir / f"{field_name}_pair_{pair_i:02d}_class{cls}_d{target_dim}_{ts}.png",
        )
    return pair_dir

# ===================== MAIN =====================
def main():
    x_tr, y_tr = load_cifar10_numpy()
    x_flat_orig = to_gray_flat(x_tr)
    print(f"[DATA] Original input dim = {x_flat_orig.shape[1]}")

    beta1_vals = np.arange(BETA1_START, BETA1_STOP, BETA1_STEP)
    beta2_vals = np.arange(BETA2_START, BETA2_STOP, BETA2_STEP)
    B2_mesh, B1_mesh = np.meshgrid(beta2_vals, beta1_vals)

    total_per_class = len(beta1_vals) * len(beta2_vals)
    print(f"[GRID] {len(beta1_vals)} x {len(beta2_vals)} = {total_per_class} points per class")

    for target_dim in TARGET_DIMS:
        print(f"\n[DIM {target_dim}] Підготовка даних ...")
        x_flat = change_input_dim(x_flat_orig, target_dim, seed=42)
        X_by_class = []
        for cls in range(10):
            idx = np.where(y_tr == cls)[0][:N_PER_CLASS]
            X_by_class.append(x_flat[idx].astype(np.float32))

        dim_dir = RUNS_DIR / f"d{target_dim}"
        dim_dir.mkdir(parents=True, exist_ok=True)

        for cls in range(10):
            print(f"[DIM {target_dim}] [CLASS {cls}] building maps ...")
            Xj, yj = build_binary_task(cls, X_by_class, N_PER_CLASS, seed=123)

            colors = np.empty((len(beta1_vals), len(beta2_vals)), dtype=object)
            A_max_map = np.full((len(beta1_vals), len(beta2_vals)), np.nan)
            A_std_map = np.full_like(A_max_map, np.nan)
            S_mean_map = np.full_like(A_max_map, np.nan)
            S_local_max_map = np.full_like(A_max_map, np.nan)
            mse_map = np.full_like(A_max_map, np.nan)

            # Повні поля для ВСІХ сусідніх пар: shape=(n_beta1,n_beta2,HIDDEN_SIZE-1)
            n_pairs = HIDDEN_SIZE - 1
            A_full_field = np.full((len(beta1_vals), len(beta2_vals), n_pairs), np.nan, dtype=np.float64)
            S_full_field = np.full_like(A_full_field, np.nan)
            Xnorm_full_field = np.full((len(beta1_vals), len(beta2_vals), HIDDEN_SIZE), np.nan, dtype=np.float64)

            # Зберігаємо профілі тільки для найближчих до FIXED_BETA1_VALUES рядків
            fixed_indices = {
                int(np.argmin(np.abs(beta1_vals - value))): float(beta1_vals[np.argmin(np.abs(beta1_vals - value))])
                for value in FIXED_BETA1_VALUES
            }
            profile_store = {
                idx: {"beta1": b1val, "A": [], "S": [], "xnorm": []}
                for idx, b1val in fixed_indices.items()
            }

            csv_rows = []
            point = 0
            for i_b1, b1 in enumerate(beta1_vals):
                for j_b2, b2 in enumerate(beta2_vals):
                    point += 1
                    print(f"  [{point}/{total_per_class}] beta1={b1:.4f}, beta2={b2:.4f}", flush=True)
                    result = train_and_get_normalized_dynamics(
                        Xj, yj,
                        input_dim=target_dim,
                        hidden_size=HIDDEN_SIZE,
                        num_hidden=NUM_HIDDEN,
                        epochs=EPOCHS_PER_POINT,
                        batch_size=BATCH_SIZE,
                        alpha=ALPHA,
                        beta1=float(b1),
                        beta2=float(b2),
                        layer_to_analyze=LAYER_TO_ANALYZE,
                        act=ACT,
                        seed=1,
                    )

                    color = color_by_D(
                        result["X_rms"], e=E_THRESHOLD_E, cutoff=CUTOFF_X_ABS,
                        ref_idx=14,
                        compare_idxs=(13,12,11,10,9,8,7,6,5,4,3,2,1,0),
                        palette=("red","orange","yellow","green","cyan","blue","violet",
                                 "#000080","#9370DB","#9932CC","#DDA0DD","#C71585","#191970","#DB7093"),
                    )

                    colors[i_b1, j_b2] = color
                    A_max_map[i_b1, j_b2] = result["A_max"]
                    A_std_map[i_b1, j_b2] = result["A_std"]
                    S_mean_map[i_b1, j_b2] = result["S_mean"]
                    S_local_max_map[i_b1, j_b2] = result["S_local_max"]
                    mse_map[i_b1, j_b2] = result["mse"]
                    A_full_field[i_b1, j_b2, :] = result["A_profile_mean"]
                    S_full_field[i_b1, j_b2, :] = result["S_local_profile_mean"]
                    Xnorm_full_field[i_b1, j_b2, :] = result["x_norm_profile_mean"]
                    csv_rows.append([
                        b1,b2,color,result["loss_final"],result["accuracy_final"],
                        result["gradient_norm_mean"],result["gradient_norm_final"],
                        result["update_norm_mean"],result["update_norm_final"],
                        result["layer_gradient_norm_mean"],result["layer_update_norm_mean"],
                        result["A_mean"],result["A_max"],result["A_std"],result["S_local_mean"],
                        result["S_local_max"],result["S_mean"],result["S_final"],
                        result["early_fraction"],result["total_steps"],result["early_steps"],
                        result["early_loss"],result["early_gradient_norm"],result["early_update_norm"],
                        result["early_layer_gradient_norm"],result["early_layer_update_norm"],
                        result["early_A"],result["early_A_std"],result["early_A_max"],
                        result["early_S"],result["early_S_std"],result["update_variance"],
                        result["update_CV"],result["early_update_variance"],result["early_update_CV"]
                    ])

                    if i_b1 in profile_store:
                        profile_store[i_b1]["A"].append(result["A_profile_mean"])
                        profile_store[i_b1]["S"].append(result["S_local_profile_mean"])
                        profile_store[i_b1]["xnorm"].append(result["x_norm_profile_mean"])

                    if SAVE_TIME_PROFILES:
                        prof_dir = dim_dir / f"class{cls}_profiles"
                        prof_dir.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(
                            prof_dir / f"b1_{b1:.5f}_b2_{b2:.5f}.npz",
                            x_history=result["x_history"],
                            x_norm_history=result["x_norm_history"],
                            A_history=result["A_history"],
                            S_local_history=result["S_local_history"],
                            S_history=result["S_history"],
                        )

            ts = timestamp()

            # 1. Стара карта режимів
            fig = plt.figure(figsize=(7, 6))
            px, py, pc = [], [], []
            for i_b1, b1 in enumerate(beta1_vals):
                for j_b2, b2 in enumerate(beta2_vals):
                    px.append(b2); py.append(b1); pc.append(colors[i_b1, j_b2])
            plt.scatter(px, py, marker="s", s=22, c=pc)
            plt.xlabel(r"$\beta_2$")
            plt.ylabel(r"$\beta_1$")
            plt.title(f"Dynamic regimes by weight corrections, class {cls}, d={target_dim}\n"
                      f"alpha={ALPHA}, epochs={EPOCHS_PER_POINT}")
            plt.tight_layout()
            plt.savefig(dim_dir / f"01_regime_class{cls}_d{target_dim}_{ts}.png", dpi=180)
            plt.close(fig)

            # 2–5. Глобальні 3D-поверхні нормованих характеристик
            save_surface(
                B2_mesh, B1_mesh, A_max_map,
                f"Maximum normalized pair amplitude A_max(beta1,beta2), class {cls}, d={target_dim}",
                r"$A_{max}$",
                dim_dir / f"02_surface_A_max_class{cls}_d{target_dim}_{ts}.png",
            )
            save_surface(
                B2_mesh, B1_mesh, S_mean_map,
                f"Global spatial synchronization loss S(beta1,beta2), class {cls}, d={target_dim}",
                r"$S=RMS_i(S_i)$",
                dim_dir / f"03_surface_S_mean_class{cls}_d{target_dim}_{ts}.png",
            )
            save_surface(
                B2_mesh, B1_mesh, S_local_max_map,
                f"Maximum local synchronization loss S_i,max(beta1,beta2), class {cls}, d={target_dim}",
                r"$S_{i,max}$",
                dim_dir / f"04_surface_S_local_max_class{cls}_d{target_dim}_{ts}.png",
            )
            save_surface(
                B2_mesh, B1_mesh, A_std_map,
                f"Spatial dispersion of normalized pair amplitude std(A_i), class {cls}, d={target_dim}",
                r"$std(A_i)$",
                dim_dir / f"05_surface_A_std_class{cls}_d{target_dim}_{ts}.png",
            )

            # 6–8. Профільні поверхні при фіксованих beta1
            for i_b1, store in profile_store.items():
                b1_fixed = store["beta1"]
                save_profile_surface(
                    beta2_vals, np.asarray(store["A"]),
                    f"A_i(i,beta2) at beta1={b1_fixed:.3f}, class {cls}, d={target_dim}",
                    r"$A_i$",
                    dim_dir / f"06_profile_A_i_b1_{b1_fixed:.3f}_class{cls}_d{target_dim}_{ts}.png",
                )
                save_profile_surface(
                    beta2_vals, np.asarray(store["S"]),
                    f"S_i(i,beta2) at beta1={b1_fixed:.3f}, class {cls}, d={target_dim}",
                    r"$S_i$",
                    dim_dir / f"07_profile_S_i_b1_{b1_fixed:.3f}_class{cls}_d{target_dim}_{ts}.png",
                )
                save_profile_surface(
                    beta2_vals, np.asarray(store["xnorm"]),
                    f"Normalized X_i(i,beta2) at beta1={b1_fixed:.3f}, class {cls}, d={target_dim}",
                    r"$X_i^{norm}$",
                    dim_dir / f"08_profile_X_norm_i_b1_{b1_fixed:.3f}_class{cls}_d{target_dim}_{ts}.png",
                )

            # 9–10. Повні поля A_i(i,beta1,beta2), S_i(i,beta1,beta2).
            # Це 4D-дані: три координати + значення. На 3D-хмарі значення кодується кольором.
            pair_indices = np.arange(n_pairs)
            save_scalar_field_scatter(
                pair_indices, beta1_vals, beta2_vals, A_full_field,
                f"Full normalized pair-amplitude field A_i(i,beta1,beta2), class {cls}, d={target_dim}",
                r"$A_i$",
                dim_dir / f"09_full_field_A_i_class{cls}_d{target_dim}_{ts}.png",
                stride_i=VOLUME_SCATTER_STRIDE_I, stride_b1=VOLUME_SCATTER_STRIDE_B1,
                stride_b2=VOLUME_SCATTER_STRIDE_B2, marker_size=VOLUME_MARKER_SIZE,
                point_alpha=FIELD_POINT_ALPHA, cmap_name=FIELD_COLORMAP,
                lower_percentile=FIELD_COLOR_PERCENTILES[0],
                upper_percentile=FIELD_COLOR_PERCENTILES[1],
                value_transform=FIELD_VALUE_TRANSFORM,
            )
            save_scalar_field_scatter(
                pair_indices, beta1_vals, beta2_vals, S_full_field,
                f"Full synchronization-loss field S_i(i,beta1,beta2), class {cls}, d={target_dim}",
                r"$S_i$",
                dim_dir / f"10_full_field_S_i_class{cls}_d{target_dim}_{ts}.png",
                stride_i=VOLUME_SCATTER_STRIDE_I, stride_b1=VOLUME_SCATTER_STRIDE_B1,
                stride_b2=VOLUME_SCATTER_STRIDE_B2, marker_size=VOLUME_MARKER_SIZE,
                point_alpha=FIELD_POINT_ALPHA, cmap_name=FIELD_COLORMAP,
                lower_percentile=FIELD_COLOR_PERCENTILES[0],
                upper_percentile=FIELD_COLOR_PERCENTILES[1],
                value_transform=FIELD_VALUE_TRANSFORM,
            )

            # Окрема 3D-поверхня beta1-beta2 для КОЖНОЇ пари нейронів.
            if SAVE_EACH_PAIR_SURFACE:
                save_all_pair_surfaces(
                    beta1_vals, beta2_vals, A_full_field, "A", r"$A_i$", dim_dir,
                    "11", cls, target_dim, ts
                )
                save_all_pair_surfaces(
                    beta1_vals, beta2_vals, S_full_field, "S", r"$S_i$", dim_dir,
                    "12", cls, target_dim, ts
                )

            # CSV summary
            out_csv = dim_dir / f"summary_normalized_SSC_class{cls}_d{target_dim}_{ts}.csv"
            with open(out_csv, "w", encoding="utf-8") as f:
                f.write("beta1,beta2,color,mse,A_mean,A_max,A_std,S_local_mean,S_local_max,S_mean,S_final\n")
                for row in csv_rows:
                    f.write(",".join(map(str, row)) + "\n")

            # Повні матриці та профілі для подальшого аналізу
            np.savez_compressed(
                dim_dir / f"matrices_normalized_SSC_class{cls}_d{target_dim}_{ts}.npz",
                beta1_vals=beta1_vals,
                beta2_vals=beta2_vals,
                A_max_map=A_max_map,
                A_std_map=A_std_map,
                S_mean_map=S_mean_map,
                S_local_max_map=S_local_max_map,
                mse_map=mse_map,
                A_full_field=A_full_field,
                S_full_field=S_full_field,
                Xnorm_full_field=Xnorm_full_field,
                pair_indices=np.arange(n_pairs),
            )
            print(f"[SAVED] class={cls}, dim={target_dim}: {out_csv}")

    print("\n[DONE] Results saved to:", RUNS_DIR.resolve())


if __name__ == "__main__":
    main()
