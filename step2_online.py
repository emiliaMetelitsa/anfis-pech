# -*- coding: utf-8 -*-
"""
Шаг 2. Онлайн-дообучение ANFIS в замкнутом контуре Simulink.

ANFIS (после шага 1) сама управляет печью в модели anfis_trubchataya_pech.slx
(anfis_learn = 1). В каждом такте (10 с) блок «ANFIS (Python)»:
  1) вычисляет положение клапана u по сети ANFIS;
  2) записывает в буфер входы сети (e/40, Δe/40) и целевое приращение Δu,
     которое дает учитель – нечеткий ПИ-закон с планированием усиления;
  3) раз в 10 тактов заново находит заключения правил методом наименьших
     квадратов по всем данным, накопленным в контуре.
Датасет онлайн-обучения собирается в самом контуре: это состояния, в которые
печь приводит сама ANFIS. Буфер и параметры сети сохраняются между прогонами.
После каждого эпизода выполняется контрольный пуск на 30 °C без обучения.
В конце параметры записываются в anfis_params.py.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import anfis_controller as ac
import matlab_link as ml
import results_io
from metrics import metrics, to_grid

HERE = ml.HERE
FIG_DIR = os.path.join(HERE, "figs")
os.makedirs(FIG_DIR, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "savefig.dpi": 150, "savefig.bbox": "tight"})
N_EPISODES = 14


def control_run():
    """Контрольный пуск 0 -> 30 °C без обучения (как в исходной модели)."""
    g = to_grid(ml.run(Tref0=30, anfis_learn=0, noise_seed=0, T_end=6000))
    return {c: metrics(g["T"][c], g["Tref"], g["u"][c]) for c in ("ПИД", "ANFIS")}


def main():
    ml.anfis_load()                               # сеть после офлайн-обучения
    ml.py_call("py.anfis_controller.clear_buffer();")
    hist = {"episode": [0], "mse_teacher": [None], "buffer": [0]}
    m0 = control_run()
    hist["control"] = [m0["ANFIS"]]
    print(f"До дообучения: σ = {m0['ANFIS']['over']:.2f} %, t_н = {m0['ANFIS']['t_rise']:.0f} с, "
          f"t_р = {m0['ANFIS']['t_reg']:.0f} с (ПИД: σ = {m0['ПИД']['over']:.2f} %)", flush=True)
    rng = np.random.default_rng(7)
    episodes = []
    for k in range(1, N_EPISODES + 1):
        p = dict(Tref0=rng.uniform(20, 40), dTref=rng.choice([-1, 1]) * rng.uniform(3, 8), t_sp=4500,
                 d_amp=rng.choice([-1, 1]) * rng.uniform(0.2, 0.6), t_d=7000, noise_seed=300 + k,
                 anfis_learn=1, T_end=9000)
        ml.run(**p)
        mse, nbuf = ml.anfis_episode_stats()
        m = control_run()["ANFIS"]
        hist["episode"].append(k); hist["mse_teacher"].append(mse); hist["buffer"].append(nbuf)
        hist["control"].append(m)
        episodes.append({kk: float(v) for kk, v in p.items()})
        print(f"эпизод {k:2d}: задание {p['Tref0']:.1f} °C, смена {p['dTref']:+.1f} °C, d = {p['d_amp']:+.2f} % | "
              f"MSE(сеть-учитель) = {mse:.2e}, буфер {nbuf:.0f} | пуск: σ = {m['over']:.2f} %, "
              f"t_н = {m['t_rise']:.0f} с, t_р = {m['t_reg']:.0f} с", flush=True)
    ml.py_call("py.anfis_controller.save();")       # параметры после дообучения -> anfis_params.py
    net = ac.load_params()
    results_io.update("online", {"episodes": episodes, "hist": hist, "p_online": net.p,
                                 "every": ac.ONLINE_EVERY, "teacher": {
                                     "kp_near": ac.KP_NEAR, "kp_far": ac.KP_FAR, "ki_near": ac.KI_NEAR,
                                     "ki_far": ac.KI_FAR, "e_big": ac.E_BIG, "k_jump": ac.K_JUMP,
                                     "de_noise": ac.DE_NOISE}, "pid_control": m0["ПИД"]})
    plot_online(hist, m0["ПИД"])
    plot_rules(results_io.load()["offline"]["p_offline"], net.p)
    ml.quit()


def plot_rules(p_off, p_on):
    """Рисунок: заключения правил f_ij = a·x1 + b·x2 + c после офлайн- и онлайн-обучения."""
    p_off, p_on = np.asarray(p_off), np.asarray(p_on)
    labels = [f"{ac.TERMS[i]},{ac.TERMS[j]}" for i in range(3) for j in range(3)]
    x = np.arange(9); w = 0.38
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.3), sharex=True)
    for k, (ax, name) in enumerate(zip(axs, ["a (при x1 = e/40)", "b (при x2 = Δe/40)", "c (свободный член)"])):
        ax.bar(x - w / 2, p_off[:, :, k].ravel(), w, color="tab:gray", label="после офлайн-обучения")
        ax.bar(x + w / 2, p_on[:, :, k].ravel(), w, color="tab:red", label="после онлайн-дообучения")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(name, fontsize=10); ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, fontsize=8)
        ax.set_xlabel("правило (терм e, терм Δe)")
    axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig_rules.png")); plt.close(fig)


def plot_online(hist, pid):
    """Рисунок: ход онлайн-дообучения (по сохраненным результатам)."""
    m0 = {"ПИД": pid}
    ep = np.array(hist["episode"])
    over = [c["over"] for c in hist["control"]]
    treg = [c["t_reg"] for c in hist["control"]]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.2))
    axs[0].semilogy(ep[1:], hist["mse_teacher"][1:], "o-")
    axs[0].set_title("Расхождение сети и учителя", fontsize=10); axs[0].set_xlabel("эпизод")
    axs[0].set_ylabel("MSE по Δu")
    axs[1].plot(ep, over, "o-", color="tab:red", label="ANFIS")
    axs[1].axhline(m0["ПИД"]["over"], color="tab:blue", ls="--", label="ПИД")
    axs[1].set_title("Перерегулирование при пуске", fontsize=10); axs[1].set_xlabel("эпизод"); axs[1].set_ylabel("σ, %")
    axs[1].legend(fontsize=8)
    axs[2].plot(ep, treg, "o-", color="tab:red", label="ANFIS")
    axs[2].axhline(m0["ПИД"]["t_reg"], color="tab:blue", ls="--", label="ПИД")
    axs[2].set_title("Время регулирования при пуске", fontsize=10); axs[2].set_xlabel("эпизод")
    axs[2].set_ylabel("t_р, с"); axs[2].legend(fontsize=8)
    for ax in axs:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig_online.png")); plt.close(fig)


if __name__ == "__main__":
    import sys
    if "--plot" in sys.argv:          # только перестроить рисунок по results_data.py
        res = results_io.load()
        plot_online(res["online"]["hist"], res["online"]["pid_control"])
        plot_rules(res["offline"]["p_offline"], res["online"]["p_online"])
    else:
        main()
