# -*- coding: utf-8 -*-
"""Показатели качества переходных процессов по данным осциллографов Scope."""
import numpy as np


def to_grid(r):
    """Данные Scope (неравномерное время решателя) -> равномерная сетка 1 с.
    T_log = [t, задание, T ПИД, T ANFIS], u_log = [t, u ПИД, u ANFIS]."""
    TL, UL = r["T_log"], r["u_log"]
    t = np.arange(0.0, np.floor(TL[-1, 0]) + 1.0)
    g = {"t": t, "Tref": np.interp(t, TL[:, 0], TL[:, 1])}
    g["T"] = {"ПИД": np.interp(t, TL[:, 0], TL[:, 2]), "ANFIS": np.interp(t, TL[:, 0], TL[:, 3])}
    g["u"] = {"ПИД": np.interp(t, UL[:, 0], UL[:, 1]), "ANFIS": np.interp(t, UL[:, 0], UL[:, 2])}
    return g


def _peaks(d):
    return [i for i in range(1, len(d) - 1) if d[i] > d[i - 1] and d[i] >= d[i + 1]]


def metrics(T, R, u, t0=0, kind="sp"):
    """Показатели по истинной (без шума) температуре на участке t >= t0, шаг 1 с.
    Смена задания (kind = "sp"), ступень ΔT = Tref_кон - T(t0):
      over – перерегулирование σ, %;  T_max – наибольшая температура, °C;
      t_max – время максимума, с (только при σ > 0,5 %);
      t_rise – время нарастания от 10 до 90 % ступени, с;
      t_reg – время регулирования: после него |e| <= 5 % ΔT, с;
      psi – степень затухания (только при σ >= 5 %);  n_osc – число выбросов за зону ±5 %.
    Возмущение (kind = "dist"): over – наибольшее отклонение, °C; t_max – время
      его достижения, с; t_reg – время возврата в зону ±0,5 °C, с.
    Общие: e_end – статическая ошибка (среднее e за последние 300 с), °C;
      iae, ise, itae; u_max, u_end – наибольшее и конечное положение клапана, %;
      tv – суммарный ход клапана, %."""
    nan = float("nan")
    T, R, u = T[t0:], R[t0:], u[t0:]
    e = R - T
    t = np.arange(len(T), dtype=float)
    res = {"t_rise": nan, "psi": nan, "n_osc": nan, "T_max": nan, "t_max": nan}
    if kind == "sp":
        y0 = T[0]
        rf = R[-1]
        step = rf - y0
        sg = np.sign(step)
        d = (T - rf) * sg
        over = max(0.0, float(d.max())) / abs(step) * 100
        tol = 0.05 * abs(step)
        x = (T - y0) / step
        if x.max() >= 0.9:
            res["t_rise"] = float(np.argmax(x >= 0.9) - np.argmax(x >= 0.1))
        k = int(np.argmax(T * sg))
        res["T_max"] = float(T[k])
        res["t_max"] = float(k) if over > 0.5 else nan
        up = [i for i in _peaks(d) if d[i] > 0]
        if up and over >= 5.0:
            a3 = d[up[1]] if len(up) > 1 else 0.0
            res["psi"] = float(1 - a3 / d[up[0]])
        cross = int(np.argmax(d >= 0)) if (d >= 0).any() else len(d)
        ext = _peaks(np.abs(d[cross:]))
        res["n_osc"] = float(sum(abs(d[cross + i]) > tol for i in ext))
    else:
        k = int(np.argmax(np.abs(e)))
        over = float(np.abs(e[k]))
        res["t_max"] = float(k)
        tol = 0.5
    out = np.where(np.abs(e) > tol)[0]
    t_reg = float(out[-1] + 1) if len(out) else 0.0
    if len(out) and out[-1] >= len(e) - 2:
        t_reg = nan
    res.update({"over": over, "t_reg": t_reg,
                "iae": float(np.abs(e).sum()), "ise": float((e ** 2).sum()),
                "itae": float((t * np.abs(e)).sum()), "tv": float(np.abs(np.diff(u)).sum()),
                "u_max": float(u.max()), "u_end": float(np.mean(u[-300:])),
                "e_end": float(np.mean(e[-300:]))})
    return res
