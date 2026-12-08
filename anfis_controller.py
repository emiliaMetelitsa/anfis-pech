# -*- coding: utf-8 -*-
"""
ANFIS-регулятор температуры продукта на выходе трубчатой печи.

Регулятор работает в контуре Simulink-модели anfis_trubchataya_pech.slx:
блок MATLAB Function «ANFIS (Python)» каждые Ts = 10 с вызывает step(e, r, learn),
перед запуском модели вызывается reset() (StartFcn -> anfis_reset.m).

Закон управления (инкрементный, «нечеткий ПИ»):
    e_k  = Tref_k - T_изм,k,   Δe_k = e_k - e_{k-1}
    x1 = e_k / 40,  x2 = Δe_k / 40   (ограничены отрезком [-1, 1])
    Δu_k = ANFIS(x1, x2) - ANFIS(0, 0),   u_k = clip(u_{k-1} + Δu_k, 0, 100) – положение клапана, %

ANFIS – сеть Такаги – Сугено первого порядка:
    2 входа x 3 гауссовых терма (N, Z, P), 9 правил
    «ЕСЛИ x1 есть A_i И x2 есть B_j, ТО y = a_ij·x1 + b_ij·x2 + c_ij».
Обучение (как в примере): гибридный алгоритм – МНК для заключений,
градиентный спуск для центров и ширин функций принадлежности.

Этап 1 (офлайн): сеть учится по записям блока PID Controller из Simulink.
Этап 2 (онлайн): сеть управляет печью в Simulink и в каждом 10-м такте
дообучается МНК на данных, накопленных в контуре. Целевое Δu для каждого
такта дает нечеткий ПИ-закон с планированием усиления (учитель).

Параметры сети хранятся в Python-модуле anfis_params.py.
"""
import importlib
import os
import sys

import numpy as np
import skfuzzy as fuzz

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS_FILE = os.path.join(HERE, "anfis_params.py")

TERMS = ["N", "Z", "P"]
E_SCALE, DE_SCALE = 40.0, 40.0     # нормирующие множители: e/40, Δe/40
DU_MAX = 3.0                       # ограничение приращения положения клапана за такт, %
U_MIN, U_MAX = 0.0, 100.0          # ход клапана, %
ONLINE_EVERY = 10                  # онлайн-дообучение раз в 10 тактов (100 с)


def normalize(e, de):
    """Входы сети: e/40 и Δe/40, ограниченные отрезком [-1, 1]."""
    return np.clip(np.asarray(e, float) / E_SCALE, -1, 1), np.clip(np.asarray(de, float) / DE_SCALE, -1, 1)


# ================================================================ учитель
# Нечеткий ПИ-закон с планированием усиления. Степень «ошибка большая»
# a = min(1, (|e|/e_б)^2) плавно переключает коэффициенты от значений «у задания»
# к значениям «далеко от задания». Скачок задания (часть Δe сверх ±1,5 °C)
# дает отдельный толчок клапана.
KP_NEAR, KP_FAR = 0.034317, 0.036754       # % на °C приращения ошибки
KI_NEAR, KI_FAR = 0.0014171, 0.0012958     # % на °C ошибки за такт
E_BIG = 25.2157                            # °C
K_JUMP = 0.057113                          # % на °C скачка задания
DE_NOISE = 1.5                             # °C: граница «обычного» приращения ошибки


def teacher(e, de):
    """Целевое приращение положения клапана Δu_T(e, Δe), %."""
    a = min(1.0, (abs(e) / E_BIG) ** 2)
    kp = KP_NEAR + (KP_FAR - KP_NEAR) * a
    ki = KI_NEAR + (KI_FAR - KI_NEAR) * a
    de_c = max(-DE_NOISE, min(DE_NOISE, de))
    return kp * de_c + K_JUMP * (de - de_c) + ki * e


# ================================================================ сеть ANFIS
class ANFIS:
    """Сугено первого порядка. mf_params: (входы, термы, 2) = (центр, ширина);
    p: (3, 3, 3) заключения правил (a, b, c), строки – терм e, столбцы – терм Δe."""

    def __init__(self, centers, sigmas):
        self.mf_params = np.zeros((2, 3, 2))
        self.mf_params[:, :, 0] = centers
        self.mf_params[:, :, 1] = sigmas
        self.p = np.zeros((3, 3, 3))

    def memberships(self, X):
        """Слой 1: mu[n, вход, терм]."""
        mu = np.zeros((len(X), 2, 3))
        for i in range(2):
            for j in range(3):
                c, s = self.mf_params[i, j]
                mu[:, i, j] = fuzz.gaussmf(X[:, i], c, s)
        return mu

    def weights(self, X):
        mu = self.memberships(X)
        w = mu[:, 0, :, None] * mu[:, 1, None, :]          # слой 2: w_ij = mu_i(x1) * mu_j(x2)
        wbar = w / w.sum(axis=(1, 2), keepdims=True)        # слой 3: нормировка
        return mu, w, wbar

    def rule_outputs(self, X):
        """Заключения правил f_ij = a_ij*x1 + b_ij*x2 + c_ij для каждой точки."""
        return (self.p[None, :, :, 0] * X[:, 0, None, None] + self.p[None, :, :, 1] * X[:, 1, None, None]
                + self.p[None, :, :, 2])

    def predict(self, X):
        _, _, wbar = self.weights(X)
        return (wbar * self.rule_outputs(X)).sum(axis=(1, 2))   # слои 4 и 5

    def mse(self, X, Y):
        return float(np.mean((Y - self.predict(X)) ** 2))

    def lse(self, X, Y, zero_weight=10.0, ridge=1e-6):
        """МНК для заключений. Строка с весом zero_weight требует Δu = 0 в точке e = Δe = 0.
        Слабая регуляризация ridge удерживает около нуля заключения правил,
        которые в данных почти не срабатывают (иначе МНК плохо обусловлен)."""
        _, _, wbar = self.weights(X)
        Wf = wbar.reshape(len(X), 9)
        A = np.hstack([Wf * X[:, :1], Wf * X[:, 1:2], Wf])
        _, _, w0 = self.weights(np.zeros((1, 2)))
        row0 = np.concatenate([np.zeros(18), w0.reshape(9)])
        A = np.vstack([A, zero_weight * row0, np.sqrt(ridge * len(X)) * np.eye(27)])
        B = np.concatenate([Y, [0.0], np.zeros(27)])
        sol, *_ = np.linalg.lstsq(A, B, rcond=None)
        self.p = np.stack([sol[:9].reshape(3, 3), sol[9:18].reshape(3, 3), sol[18:].reshape(3, 3)], axis=-1)

    def gradient(self, X, Y):
        """Аналитический градиент MSE по центрам и ширинам."""
        mu, w, wbar = self.weights(X)
        F = self.rule_outputs(X)
        y = (wbar * F).sum(axis=(1, 2))
        eps = Y - y
        W = w.sum(axis=(1, 2))
        g = np.zeros_like(self.mf_params)
        for i in range(2):
            other = mu[:, 1 - i, :]
            for j in range(3):
                Fj = F[:, j, :] if i == 0 else F[:, :, j]
                dy_dmu = ((Fj - y[:, None]) * other).sum(axis=1) / W
                c, s = self.mf_params[i, j]
                d = X[:, i] - c
                g[i, j, 0] = -2 * np.mean(eps * dy_dmu * mu[:, i, j] * d / s ** 2)
                g[i, j, 1] = -2 * np.mean(eps * dy_dmu * mu[:, i, j] * d ** 2 / s ** 3)
        return g

    def numeric_gradient(self, X, Y, h=1e-6):
        g = np.zeros_like(self.mf_params)
        for idx in np.ndindex(*self.mf_params.shape):
            old = self.mf_params[idx]
            self.mf_params[idx] = old + h; ep = self.mse(X, Y)
            self.mf_params[idx] = old - h; em = self.mse(X, Y)
            self.mf_params[idx] = old
            g[idx] = (ep - em) / (2 * h)
        return g

    def apply_step(self, g, step):
        p = self.mf_params - step * g
        for i in range(2):                                   # порядок N < Z < P
            c = np.sort(p[i, :, 0])
            p[i, :, 0] = np.clip(c, -1.0, 1.0)
        p[:, :, 1] = np.maximum(p[:, :, 1], 0.05)            # ширины положительны
        self.mf_params = p

    def fit(self, X_tr, Y_tr, X_val, Y_val, epochs=60, step=5.0):
        """Гибридное обучение. Эпоха: МНК, шаг градиентного спуска, повторный МНК.
        Если ошибка выросла, шаг отменяется и уменьшается вдвое.
        Итоговые параметры берутся с эпохи с наименьшей ошибкой на валидации."""
        hist = {"train": [self.mse(X_tr, Y_tr)], "val": [self.mse(X_val, Y_val)], "step": [step]}
        best = (np.inf, None, None, 0)
        for ep in range(1, epochs + 1):
            self.lse(X_tr, Y_tr)
            e0 = self.mse(X_tr, Y_tr)
            saved = (self.mf_params.copy(), self.p.copy())
            self.apply_step(self.gradient(X_tr, Y_tr), step)
            self.lse(X_tr, Y_tr)
            if self.mse(X_tr, Y_tr) > e0:
                self.mf_params, self.p = saved
                step /= 2
            tr, va = self.mse(X_tr, Y_tr), self.mse(X_val, Y_val)
            hist["train"].append(tr); hist["val"].append(va); hist["step"].append(step)
            if va < best[0]:
                best = (va, self.mf_params.copy(), self.p.copy(), ep)
        self.mf_params, self.p = best[1], best[2]
        hist["best_epoch"] = best[3]
        return hist


# ================================================================ хранение параметров
def save_params(net, path=PARAMS_FILE, note=""):
    """Записывает параметры сети в Python-модуль anfis_params.py."""
    def fmt(a):
        return repr(np.round(np.asarray(a), 10).tolist())
    with open(path, "w", encoding="utf-8") as f:
        f.write("# -*- coding: utf-8 -*-\n")
        f.write(f'"""Параметры ANFIS-регулятора (файл создается автоматически). {note}"""\n')
        f.write(f"CENTERS = {fmt(net.mf_params[:, :, 0])}\n")
        f.write(f"SIGMAS = {fmt(net.mf_params[:, :, 1])}\n")
        f.write("# P[i][j] = [a, b, c]: заключение правила (терм i ошибки, терм j приращения)\n")
        f.write(f"P = {fmt(net.p)}\n")


def load_params(path=PARAMS_FILE):
    """Читает anfis_params.py и возвращает сеть ANFIS."""
    folder = os.path.dirname(path)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    mod = importlib.import_module("anfis_params")
    mod = importlib.reload(mod)
    net = ANFIS(np.array(mod.CENTERS), np.array(mod.SIGMAS))
    net.p = np.array(mod.P, float)
    return net


# ================================================================ работа в контуре Simulink
_net = None
_st = {"u": 0.0, "e_prev": 0.0, "k": 0, "y0": 0.0}
_buf_x, _buf_y = [], []          # данные, накопленные в контуре: входы сети и Δu учителя
_ep = {"n": 0, "sq": 0.0}        # расхождение сети и учителя в текущем прогоне


def load():
    """Загрузить сеть из anfis_params.py (вызывается при первом запуске и после офлайн-обучения)."""
    global _net
    _net = load_params() if os.path.exists(PARAMS_FILE) else None


def save(note="после онлайн-дообучения в контуре Simulink"):
    if _net is not None:
        save_params(_net, note=note)


def clear_buffer():
    _buf_x.clear(); _buf_y.clear()


def reset():
    """Начало прогона модели: печь и регулятор в покое."""
    if _net is None:
        load()
    _st.update(u=0.0, e_prev=0.0, k=0)
    _st["y0"] = float(_net.predict(np.zeros((1, 2)))[0]) if _net is not None else 0.0
    _ep.update(n=0, sq=0.0)


def step(e, r, learn=0.0):
    """Один такт (10 с): ошибка e, задание r -> положение клапана u, %.
    При learn = 1 сеть дообучается в контуре."""
    if _net is None:
        return 0.0
    e = float(e)
    de = e - _st["e_prev"]
    x1, x2 = normalize(e, de)
    X = np.array([[x1, x2]])
    du = float(np.clip(_net.predict(X)[0] - _st["y0"], -DU_MAX, DU_MAX))
    _st["u"] = float(np.clip(_st["u"] + du, U_MIN, U_MAX))
    _st["e_prev"] = e
    if learn >= 0.5:
        du_t = teacher(e, de)
        _ep["n"] += 1; _ep["sq"] += (du - du_t) ** 2
        _buf_x.append((float(x1), float(x2))); _buf_y.append(du_t)
        _st["k"] += 1
        if _st["k"] % ONLINE_EVERY == 0:                      # онлайн-дообучение заключений (МНК)
            _net.lse(np.array(_buf_x), np.array(_buf_y))
            _st["y0"] = float(_net.predict(np.zeros((1, 2)))[0])
    return _st["u"]


def episode_stats():
    """Среднеквадратичное расхождение сети и учителя за прогон и размер буфера."""
    return [(_ep["sq"] / _ep["n"]) if _ep["n"] else 0.0, float(len(_buf_y))]
