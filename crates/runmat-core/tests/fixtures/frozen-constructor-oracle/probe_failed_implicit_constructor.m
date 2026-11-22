% Run from this directory in MATLAB R2026a. Record whether the constructor
% catches the failure and whether the second access enters the parent again.
global constructorProbeAttempts
constructorProbeAttempts = 0;
try
    value = FailingConstructorProbeChild(); %#ok<NASGU>
    fprintf("outside:success\n");
catch err
    fprintf("outside:%s\n", err.identifier);
end
fprintf("attempts:%d\n", constructorProbeAttempts);
