# -*- coding: utf-8 -*-
"""Хранение результатов шагов в Python-модуле results_data.py."""
import importlib
import os
import pprint
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "results_data.py")


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if x != x else float(f"{float(x):.10g}")
    if isinstance(x, np.integer):
        return int(x)
    return x


def load():
    if not os.path.exists(PATH):
        return {}
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    mod = importlib.reload(importlib.import_module("results_data"))
    return dict(mod.RESULTS)


def update(section, data):
    res = load()
    res[section] = _plain(data)
    with open(PATH, "w", encoding="utf-8") as f:
        f.write("# -*- coding: utf-8 -*-\n")
        f.write('"""Результаты шагов 1-3 (файл создается автоматически)."""\n')
        f.write("RESULTS = " + pprint.pformat(res, width=110, sort_dicts=False) + "\n")
