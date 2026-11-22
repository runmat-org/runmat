classdef FailingConstructorProbeParent < handle
    properties
        ProbeValue = 1
    end
    methods
        function obj = FailingConstructorProbeParent()
            global constructorProbeAttempts
            constructorProbeAttempts = constructorProbeAttempts + 1;
            fprintf("parent:%d\n", constructorProbeAttempts);
            error("ConstructorOracle:Failed", "Superclass initializer failed");
        end
    end
end
