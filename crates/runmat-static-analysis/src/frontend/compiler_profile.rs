use runmat_hir::{EntrypointId, HirAssembly, HirError, LoweringContext, LoweringResult};
use runmat_mir::{analysis::AnalysisStore, MirAssembly};
use runmat_parser::{ParseProfile, ParserOptions, Program};
use runmat_vm::{Bytecode, CompileError, FunctionRegistry, VmAssemblyLayout};

/// VM functions compiled for source with no synthetic script entrypoint.
/// A selected compiler can supply the checked frame layout at this boundary
/// rather than asking a legacy consumer to derive it again.
pub(super) struct FrontendFunctionInventory {
    pub registry: FunctionRegistry,
    pub layout: Option<VmAssemblyLayout>,
}

/// Canonical stages for one frontend profile. The frontend owns diagnostics,
/// MIR analysis, and function-only or declaration-only product construction.
#[derive(Clone, Copy)]
pub(super) struct FrontendCompilerHooks {
    pub lower_hir: fn(&Program, &LoweringContext<'_>) -> Result<LoweringResult, HirError>,
    pub lower_mir: fn(&HirAssembly) -> Result<MirAssembly, HirError>,
    pub compile_script: fn(
        &HirAssembly,
        &MirAssembly,
        EntrypointId,
        &AnalysisStore,
    ) -> Result<Bytecode, CompileError>,
    pub compile_functions: fn(
        &HirAssembly,
        &MirAssembly,
        &AnalysisStore,
    ) -> Result<FrontendFunctionInventory, CompileError>,
}

impl Default for FrontendCompilerHooks {
    fn default() -> Self {
        Self {
            lower_hir: runmat_hir::lower,
            lower_mir: runmat_mir::lowering::lower_assembly,
            compile_script: runmat_vm::compile_with_analysis,
            compile_functions,
        }
    }
}

fn compile_functions(
    hir: &HirAssembly,
    mir: &MirAssembly,
    analysis: &AnalysisStore,
) -> Result<FrontendFunctionInventory, CompileError> {
    let (registry, layout) = runmat_vm::compile_function_registry_with_layout(hir, mir, analysis)?;
    Ok(FrontendFunctionInventory {
        registry,
        layout: Some(layout),
    })
}

/// Shared parser and compiler stages for one frontend operation. Every
/// profile preserves ignored `~` input positions through execution.
#[derive(Clone, Copy, Default)]
pub struct FrontendProfile {
    pub(super) hooks: FrontendCompilerHooks,
}

impl FrontendProfile {
    /// Parse primary or companion sources with the same syntax the
    /// compiler stages accept, including help read from that source.
    pub fn parse_profile(self, options: ParserOptions) -> ParseProfile {
        options.into()
    }
}
