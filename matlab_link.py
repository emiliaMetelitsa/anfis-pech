# -*- coding: utf-8 -*-
"""Связь Python -> MATLAB/Simulink через MATLAB Engine API.
Python только запускает модель anfis_trubchataya_pech.slx (печь, ПИД и блок
ANFIS находятся в Simulink) и получает данные осциллографов Scope."""
import os

import numpy as np
import matlab.engine

HERE = os.path.dirname(os.path.abspath(__file__))
_eng = None


def engine():
    global _eng
    if _eng is None:
        print("Запуск MATLAB Engine...", flush=True)
        _eng = matlab.engine.start_matlab()
        _eng.cd(HERE, nargout=0)
    return _eng


def run(**p):
    """Один прогон модели. Параметры – переменные модели: Tref0, dTref, t_sp,
    d_amp, t_d, noise_seed, anfis_learn, T_end."""
    r = engine().run_pech({k: float(v) for k, v in p.items()}, nargout=1)
    out = {k: np.asarray(v, float) for k, v in r.items()}
    return {k: (v.ravel() if v.ndim == 2 and v.shape[1] == 1 else v) for k, v in out.items()}


def py_call(code):
    """Выполнить команду для Python внутри MATLAB (там работает блок ANFIS)."""
    engine().eval(code, nargout=0)


def anfis_load():
    """Загрузить в блок ANFIS параметры из anfis_params.py."""
    py_call("anfis_reset; py.anfis_controller.load();")


def anfis_episode_stats():
    v = engine().eval("double(py.list(py.anfis_controller.episode_stats()))", nargout=1)
    return np.asarray(v, float).ravel()


def plot_scope(r, title, path):
    """Рисунок по данным Scope средствами MATLAB (plot_scope.m)."""
    engine().plot_scope(matlab.double(r["T_log"].tolist()), matlab.double(r["u_log"].tolist()),
                        title, path, nargout=0)


def quit():
    global _eng
    if _eng is not None:
        _eng.quit()
        _eng = None


def export_model_image(path):
    """Схема модели в PNG. Нужен MATLAB с графическим окном: без него иконки
    части блоков (Step, Scope, ZOH) не отрисовываются."""
    quit()
    eng = matlab.engine.start_matlab("-desktop")
    eng.cd(HERE, nargout=0)
    mdl = "anfis_trubchataya_pech"
    eng.eval(f"open_system('{mdl}'); pause(4); set_param('{mdl}', 'ZoomFactor', 'FitSystem'); pause(2);", nargout=0)
    eng.eval(f"print('-s{mdl}', '-dpng', '-r150', '{path}'); close_system('{mdl}', 0);", nargout=0)
    eng.quit()
