# -*- coding: utf-8 -*-
"""
Шаг 3. Сравнение ПИД и ANFIS в Simulink.

Оба регулятора работают в одной модели одновременно: два одинаковых контура
с общими заданием, шумом датчика и возмущением. ANFIS работает с параметрами
после онлайн-дообучения (anfis_learn = 0). Опыты:
  1) пуск печи на задание 30 °C (исходный сценарий модели), 6000 с;
  2) смена задания 30 -> 36 °C в момент 4000 с;
  3) снижение теплоты сгорания газа: возмущение d = -0,5 % на входе печи в момент 4000 с.
Рисунки строятся в MATLAB по данным осциллографов Scope (plot_scope.m).
Показатели качества: metrics.py, результаты – results_data.py.
"""
import os

import matlab_link as ml
import results_io
from metrics import metrics, to_grid

HERE = ml.HERE
FIG_DIR = os.path.join(HERE, "figs")
os.makedirs(FIG_DIR, exist_ok=True)

TESTS = [
    ("Пуск печи на задание 30 °C", dict(Tref0=30, T_end=6000), 0, "sp"),
    ("Смена задания 30 → 36 °C", dict(Tref0=30, dTref=6, t_sp=4000, T_end=9000), 4000, "sp"),
    ("Снижение теплоты сгорания газа (d = −0,5 %)", dict(Tref0=30, d_amp=-0.5, t_d=4000, T_end=9000), 4000, "dist"),
]


def main():
    ml.anfis_load()
    res = []
    for i, (name, p, t0, kind) in enumerate(TESTS, 1):
        r = ml.run(anfis_learn=0, noise_seed=0, **p)
        ml.plot_scope(r, name, os.path.join(FIG_DIR, f"fig_test{i}.png"))
        g = to_grid(r)
        m = {c: metrics(g["T"][c], g["Tref"], g["u"][c], t0, kind) for c in ("ПИД", "ANFIS")}
        res.append({"name": name, "kind": kind, "t0": t0, "params": p, "m": m})
        print(f"\n{name}")
        for c, v in m.items():
            print(f"  {c:6s} σ/откл = {v['over']:6.2f}  t_н = {v['t_rise']:6.0f}  t_max = {v['t_max']:6.0f}  "
                  f"t_р = {v['t_reg']:6.0f}  IAE = {v['iae']:8.0f}  TV = {v['tv']:5.2f}  "
                  f"u_max = {v['u_max']:.2f}  e_ст = {v['e_end']:+.3f}", flush=True)
    results_io.update("tests", res)
    ml.export_model_image(os.path.join(FIG_DIR, "model_anfis_trubchataya_pech.png"))


if __name__ == "__main__":
    main()
