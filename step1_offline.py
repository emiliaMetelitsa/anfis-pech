# -*- coding: utf-8 -*-
"""
Шаг 1. Офлайн-обучение ANFIS по данным ПИД-регулятора из Simulink.

Модель anfis_trubchataya_pech.slx запускается в серии случайных эпизодов:
пуск печи на задание 20–40 °C, смена задания на ±3…8 °C, возмущение
d = ±0,2…0,6 % на входе печи, разный шум датчика. В каждом эпизоде с тактом
10 с записываются вход блока PID Controller (ошибка e_k) и его выход u_k.
Выборка: (e_k, Δe_k) -> Δu_k = u_k - u_{k-1}.

Сеть ANFIS (2 входа x 3 гауссовых терма, 9 правил Сугено первого порядка)
обучается гибридным алгоритмом. Результат записывается в anfis_params.py.
"""
import os
import sys

import numpy as np
import skfuzzy as fuzz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

import anfis_controller as ac
import matlab_link as ml
import results_io

HERE = ml.HERE
FIG_DIR = os.path.join(HERE, "figs")
DATA_DIR = os.path.join(HERE, "data")
os.makedirs(FIG_DIR, exist_ok=True); os.makedirs(DATA_DIR, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "savefig.dpi": 150, "savefig.bbox": "tight"})


# ---------------------------------------------------------------- данные из Simulink
def random_episode(rng, seed):
    return dict(Tref0=rng.uniform(20, 40), dTref=rng.choice([-1, 1]) * rng.uniform(3, 8),
                t_sp=rng.uniform(3500, 5000), d_amp=rng.choice([-1, 1]) * rng.uniform(0.2, 0.6),
                t_d=rng.uniform(6000, 7000), noise_seed=seed, anfis_learn=0, T_end=9000)


def make_dataset(n_episodes, rng, seed0):
    E, DE, DU = [], [], []
    for k in range(n_episodes):
        p = random_episode(rng, seed0 + k)
        r = ml.run(**p)
        e, u = r["e_pid"], r["u_pid"]          # вход и выход блока PID Controller, такт 10 с
        E.append(e); DE.append(np.diff(e, prepend=0.0)); DU.append(np.diff(u, prepend=0.0))
        print(f"  эпизод {k + 1}: задание {p['Tref0']:.1f} °C, смена {p['dTref']:+.1f} °C, "
              f"возмущение {p['d_amp']:+.2f} %, точек {len(e)}", flush=True)
    e, de, du = np.concatenate(E), np.concatenate(DE), np.concatenate(DU)
    x1, x2 = ac.normalize(e, de)
    return np.c_[x1, x2], du, e, de


# ---------------------------------------------------------------- рисунки
def draw_structure(path):
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.set_xlim(0, 11); ax.set_ylim(-0.3, 5.6); ax.axis("off")
    xs = [0.5, 2.2, 4.4, 6.4, 8.4, 10.2]
    names = ["Входы", "Слой 1\nфаззификация", "Слой 2\nправила", "Слой 3\nнормировка",
             "Слой 4\nзаключения", "Слой 5\nсумма"]
    for x, t in zip(xs, names):
        ax.text(x, 5.55, t, ha="center", va="top", fontsize=9, fontweight="bold")
    ys_in = [3.6, 1.2]
    ys_mf = [4.4, 3.6, 2.8, 2.0, 1.2, 0.4]
    ys_r = np.linspace(4.5, 0.3, 9)
    for y, t in zip(ys_in, ["e/40", "Δe/40"]):
        ax.text(xs[0], y, t, ha="center", va="center", fontsize=11)
    for k, y in enumerate(ys_mf):
        ax.add_patch(FancyBboxPatch((xs[1] - .45, y - .25), .9, .5, boxstyle="round,pad=0.02",
                                    fc="#dce9f7", ec="k", lw=.8))
        ax.text(xs[1], y, ("e:" if k < 3 else "Δe:") + ac.TERMS[k % 3], ha="center", va="center", fontsize=8)
        ax.plot([xs[0] + .35, xs[1] - .45], [ys_in[k // 3], y], color="#666", lw=.6)
    for r, y in enumerate(ys_r):
        i, j = divmod(r, 3)
        for yy in (ys_mf[i], ys_mf[3 + j]):
            ax.plot([xs[1] + .45, xs[2] - .2], [yy, y], color="#999", lw=.4)
        ax.add_patch(Circle((xs[2], y), .2, fc="white", ec="k", lw=.8))
        ax.text(xs[2], y, "П", ha="center", va="center", fontsize=7)
        ax.add_patch(Circle((xs[3], y), .2, fc="white", ec="k", lw=.8))
        ax.text(xs[3], y, "N", ha="center", va="center", fontsize=7)
        ax.plot([xs[2] + .2, xs[3] - .2], [y, y], color="#666", lw=.6)
        ax.add_patch(FancyBboxPatch((xs[4] - .45, y - .19), .9, .38, boxstyle="round,pad=0.02",
                                    fc="#fde3c8", ec="k", lw=.8))
        ax.text(xs[4], y, f"ŵ{i + 1}{j + 1}·f{i + 1}{j + 1}", ha="center", va="center", fontsize=7)
        ax.plot([xs[3] + .2, xs[4] - .45], [y, y], color="#666", lw=.6)
        ax.plot([xs[4] + .45, xs[5] - .25], [y, 2.4], color="#999", lw=.4)
    ax.add_patch(Circle((xs[5], 2.4), .25, fc="white", ec="k"))
    ax.text(xs[5], 2.4, "Σ", ha="center", va="center", fontsize=11)
    ax.annotate("", xy=(xs[5] + .75, 2.4), xytext=(xs[5] + .25, 2.4), arrowprops=dict(arrowstyle="->"))
    ax.text(xs[5] + .5, 2.65, "Δu", ha="center", fontsize=10)
    fig.savefig(path); plt.close(fig)


# ---------------------------------------------------------------- основной сценарий
def main():
    res = {}
    dpath = os.path.join(DATA_DIR, "pid_dataset.npz")
    if "--reuse" in sys.argv and os.path.exists(dpath):     # данные уже собраны в Simulink
        z = np.load(dpath)
        X_tr, Y_tr, X_val, Y_val, X_te, Y_te = (z[k] for k in ("X_tr", "Y_tr", "X_val", "Y_val", "X_te", "Y_te"))
        e_tr, de_tr = z["e_tr"], z["de_tr"]
    else:
        rng = np.random.default_rng(2026)
        print("Сбор данных в Simulink (контур ПИД):", flush=True)
        X_tr, Y_tr, e_tr, de_tr = make_dataset(16, rng, 1)
        X_val, Y_val, _, _ = make_dataset(4, rng, 101)
        X_te, Y_te, _, _ = make_dataset(4, rng, 201)
        np.savez(dpath, X_tr=X_tr, Y_tr=Y_tr, X_val=X_val, Y_val=Y_val, X_te=X_te, Y_te=Y_te,
                 e_tr=e_tr, de_tr=de_tr)
    print(f"Выборки: обучающая {len(X_tr)}, валидационная {len(X_val)}, тестовая {len(X_te)} точек")
    res["data"] = {"train": len(X_tr), "val": len(X_val), "test": len(X_te),
                   "episodes": [16, 4, 4]}

    centers0 = np.array([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]])
    sigmas0 = np.array([[0.50, 0.40, 0.50], [0.50, 0.40, 0.50]])
    model = ac.ANFIS(centers0, sigmas0)
    print("Параметров:", model.mf_params.size + model.p.size)

    m_chk = ac.ANFIS(centers0, sigmas0); m_chk.lse(X_tr, Y_tr)
    gdiff = float(np.abs(m_chk.gradient(X_tr, Y_tr) - m_chk.numeric_gradient(X_tr, Y_tr)).max())
    print(f"Проверка градиента: max |аналит. - числ.| = {gdiff:.1e}")
    res["grad_check"] = gdiff

    hist = model.fit(X_tr, Y_tr, X_val, Y_val, epochs=40, step=5.0)
    res["mse"] = {"lse_only": [m_chk.mse(X_tr, Y_tr), m_chk.mse(X_val, Y_val), m_chk.mse(X_te, Y_te)],
                  "hybrid": [model.mse(X_tr, Y_tr), model.mse(X_val, Y_val), model.mse(X_te, Y_te)],
                  "best_epoch": hist["best_epoch"], "var_test": float(Y_te.var())}
    res["r2_test"] = 1 - model.mse(X_te, Y_te) / float(Y_te.var())
    print(f"MSE только МНК (обуч/вал/тест): {np.round(res['mse']['lse_only'], 9)}")
    print(f"MSE гибрид (обуч/вал/тест): {np.round(res['mse']['hybrid'], 9)}, "
          f"эпоха {hist['best_epoch']}, R2 тест = {res['r2_test']:.5f}")
    lin = np.linalg.lstsq(np.c_[de_tr, e_tr], Y_tr, rcond=None)[0]
    res["pid_increment_fit"] = lin.tolist()
    print(f"ПИД в приращениях: du = {lin[0]:.4f}*de + {lin[1]:.5f}*e")

    res["mf"] = {"centers0": centers0, "sigmas0": sigmas0,
                 "centers": model.mf_params[:, :, 0], "sigmas": model.mf_params[:, :, 1]}
    res["p_offline"] = model.p
    ac.save_params(model, note="после офлайн-обучения по данным ПИД-регулятора")
    results_io.update("offline", res)

    # кривые обучения
    ep = np.arange(len(hist["train"]))
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.semilogy(ep, hist["train"], label="обучающая")
    ax.semilogy(ep, hist["val"], label="валидационная")
    ax.axvline(hist["best_epoch"], color="gray", ls="--", lw=1, label="выбранная эпоха")
    ax.set_xlabel("эпоха (0 – до обучения)"); ax.set_ylabel("MSE по Δu"); ax.legend(fontsize=8)
    fig.savefig(os.path.join(FIG_DIR, "fig_train_mse.png")); plt.close(fig)

    plot_mf(model.mf_params[:, :, 0], model.mf_params[:, :, 1])

    # воспроизведение ПИД на тестовом эпизоде
    n = len(Y_te) // 4
    yp = model.predict(X_te[:n])
    fig, ax = plt.subplots(figsize=(9, 3))
    t = np.arange(n) * 10
    ax.plot(t, Y_te[:n], lw=1.5, label="ПИД (Simulink)")
    ax.plot(t, yp, "--", lw=1.2, label="ANFIS")
    ax.set_xlabel("время, с"); ax.set_ylabel("Δu за такт, %"); ax.set_ylim(-0.1, 0.15)
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(FIG_DIR, "fig_imitation.png")); plt.close(fig)

    draw_structure(os.path.join(FIG_DIR, "fig_structure.png"))
    ml.quit()


def plot_mf(centers, sigmas):
    """Функции принадлежности сети. После обучения они практически совпадают
    с начальными (центры сдвигаются меньше чем на 0,001), поэтому показаны одной линией."""
    centers, sigmas = np.asarray(centers), np.asarray(sigmas)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.2))
    x = np.linspace(-1, 1, 400)
    for i, (ax, var) in enumerate(zip(axs, ["x1 = e/40", "x2 = Δe/40"])):
        for j, col in enumerate(["tab:blue", "tab:green", "tab:red"]):
            c, s = centers[i, j], sigmas[i, j]
            ax.plot(x, fuzz.gaussmf(x, c, s), color=col, lw=2, label=f"{ac.TERMS[j]}: c = {c:+.2f}, σ = {s:.2f}")
        ax.set_xlabel(var); ax.set_ylabel("μ"); ax.legend(fontsize=8, loc="center right")
    fig.savefig(os.path.join(FIG_DIR, "fig_mf.png")); plt.close(fig)


if __name__ == "__main__":
    if "--plot" in sys.argv:          # только перестроить рисунок ФП по results_data.py
        mf = results_io.load()["offline"]["mf"]
        plot_mf(mf["centers"], mf["sigmas"])
    else:
        main()
