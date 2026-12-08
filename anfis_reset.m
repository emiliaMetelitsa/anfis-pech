function anfis_reset()
% ANFIS_RESET  Вызывается из StartFcn модели перед каждым запуском:
% подключает Python, добавляет папку проекта в путь поиска модулей Python
% и сбрасывает состояние регулятора (u = 0, e_prev = 0).
% Сеть загружается из anfis_params.py при первом вызове.
% Python: если рядом с моделью есть папка .venv, берется он; иначе тот,
% что выбран в MATLAB командой pyenv (нужны пакеты numpy и scikit-fuzzy).
here = fileparts(mfilename('fullpath'));
venv = fullfile(here, '.venv', 'Scripts', 'python.exe');
pe = pyenv;
if pe.Status == "NotLoaded" && isfile(venv)
    pyenv('Version', venv, 'ExecutionMode', 'InProcess');
end
P = py.sys.path;
if count(P, here) == 0
    insert(P, int32(0), here);
end
py.anfis_controller.reset();
end
