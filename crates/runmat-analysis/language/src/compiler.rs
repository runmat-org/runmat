use crate::{
    bind_program, build_module_graph, AnalysisOperationCatalog, BoundFeaProgram, CheckRequest,
    ExecutionProfileSource, FeaModuleGraph, FeaModuleSource, GeometryInspectionSource,
    ModuleGraphRequest, ParsedFeaModule, RunMatFunctionSource, SourceModule,
};

pub trait FeaCompilerHost:
    FeaModuleSource
    + RunMatFunctionSource
    + GeometryInspectionSource
    + ExecutionProfileSource
    + AnalysisOperationCatalog
{
}

impl<T> FeaCompilerHost for T where
    T: FeaModuleSource
        + RunMatFunctionSource
        + GeometryInspectionSource
        + ExecutionProfileSource
        + AnalysisOperationCatalog
{
}

pub struct FeaCompiler<'a, H: FeaCompilerHost + ?Sized> {
    host: &'a H,
}

impl<'a, H: FeaCompilerHost + ?Sized> FeaCompiler<'a, H> {
    pub fn new(host: &'a H) -> Self {
        Self { host }
    }

    pub fn parse(&self, source: SourceModule) -> ParsedFeaModule {
        ParsedFeaModule::from_source(source)
    }

    pub fn build_module_graph(&self, request: ModuleGraphRequest) -> FeaModuleGraph {
        build_module_graph(self.host, request)
    }

    pub fn check_bindings(&self, request: CheckRequest) -> BoundFeaProgram {
        let graph = self.build_module_graph(request.modules);
        bind_program(self.host, graph)
    }

    pub fn check(&self, request: CheckRequest) -> crate::CheckedFeaProgram {
        let bound = self.check_bindings(request);
        crate::check_program(self.host, bound)
    }
}
