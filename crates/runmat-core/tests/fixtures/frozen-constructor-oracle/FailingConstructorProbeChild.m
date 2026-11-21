classdef FailingConstructorProbeChild < FailingConstructorProbeParent
    methods
        function obj = FailingConstructorProbeChild()
            try
                disp(obj.ProbeValue);
            catch err
                fprintf("inside:first:%s\n", err.identifier);
            end
            try
                disp(obj.ProbeValue);
            catch err
                fprintf("inside:second:%s\n", err.identifier);
            end
        end
    end
end
