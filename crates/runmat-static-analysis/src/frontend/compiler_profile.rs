use runmat_hir::{EntrypointId, HirAssembly, HirError, LoweringContext, LoweringResult};
use runmat_mir::{analysis::AnalysisStore, MirAssembly};
use runmat_parser::{ParseProfile, ParserOptions, Program};
use runmat_vm::{Bytecode, CompileError, FunctionRegistry, VmAssemblyLayout};

/// VM functions compiled for source with no synthetic script entrypoint.
/// A selected compiler can supply the checked frame layout at this boundary
/// rather than asking a legacy consumer to derive it again.
pub struct FrontendFunctionInventory {
    pub registry: FunctionRegistry,
    pub layout: Option<VmAssemblyLayout>,
}

/// The owning compiler stages for a selected executable input profile.
/// Each stage must preserve the incoming source IDs and positional inputs.
/// The frontend still owns diagnostics, MIR analysis, and the construction
/// of a function-only or declaration-only bytecode envelope.
#[derive(Clone, Copy)]
pub struct FrontendCompilerHooks {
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
            compile_functions: compile_legacy_functions,
        }
    }
}

fn compile_legacy_functions(
    hir: &HirAssembly,
    mir: &MirAssembly,
    analysis: &AnalysisStore,
) -> Result<FrontendFunctionInventory, CompileError> {
    let functions =
        runmat_vm::compile_semantic_function_registry_with_analysis(hir, mir, analysis)?;
    Ok(FrontendFunctionInventory {
        registry: FunctionRegistry::new(functions),
        layout: None,
    })
}

/// Shared parser and compiler selection for one frontend operation. Selecting
/// syntax here neither admits a portable executable nor changes the default
/// compiler for another caller.
#[derive(Clone, Copy, Default)]
pub struct FrontendProfile {
    ordered_inputs: bool,
    pub(super) hooks: FrontendCompilerHooks,
}

impl FrontendProfile {
    /// Use the caller's ordered-aware HIR, MIR and VM stages together.
    /// Hooks retain the ordinary ABI when the source has only named inputs.
    pub fn selected_ordered_inputs(hooks: FrontendCompilerHooks) -> Self {
        Self {
            ordered_inputs: true,
            hooks,
        }
    }

    /// Select the same syntax when the caller parses primary or companion
    /// sources separately, or reads help from that exact authored source.
    pub fn parse_profile(self, options: ParserOptions) -> ParseProfile {
        if self.ordered_inputs {
            ParseProfile::selected_ordered_inputs(options)
        } else {
            options.into()
        }
    }
}
