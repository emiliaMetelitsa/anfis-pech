function r = run_pech(p)
% RUN_PECH  Запуск модели anfis_trubchataya_pech с параметрами сценария.
%   p – структура: Tref0, dTref, t_sp, d_amp, t_d, noise_seed, anfis_learn, T_end.
%   Возвращает данные осциллографов Scope (T_log = [t, задание, T ПИД, T ANFIS],
%   u_log = [t, u ПИД, u ANFIS]) и записи блока PID Controller с тактом 10 с (e_pid – вход, u_pid – выход).
here = fileparts(mfilename('fullpath'));
mdl = 'anfis_trubchataya_pech';
if ~bdIsLoaded(mdl)
    load_system(fullfile(here, [mdl '.slx']));
end
in = Simulink.SimulationInput(mdl);
f = fieldnames(p);
for i = 1:numel(f)
    in = in.setVariable(f{i}, double(p.(f{i})), 'Workspace', mdl);
end
out = sim(in);
r.T_log = scope_matrix(out.T_log);
r.u_log = scope_matrix(out.u_log);
r.e_pid = out.e_pid(:);  r.u_pid = out.u_pid(:);
end


function M = scope_matrix(s)
% Данные Scope (Structure with time) -> матрица [t, вход 1, вход 2, ...].
M = s.time(:);
for k = 1:numel(s.signals)
    M = [M, double(s.signals(k).values(:))]; %#ok<AGROW>
end
end
