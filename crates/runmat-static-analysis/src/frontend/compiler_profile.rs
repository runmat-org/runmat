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

fn compile_ordered_functions(
    hir: &HirAssembly,
    mir: &MirAssembly,
    analysis: &AnalysisStore,
) -> Result<FrontendFunctionInventory, CompileError> {
    let (registry, layout) =
        runmat_vm::compile_selected_ordered_function_registry(hir, mir, analysis)?;
    Ok(FrontendFunctionInventory {
        registry,
        layout: Some(layout),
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
    /// Use the checked ordered HIR, MIR and VM stages together.
    /// Named-only source keeps the ordinary ABI; selecting this profile
    /// does not enable portable transport or change the default frontend.
    pub fn selected_ordered_inputs() -> Self {
        Self {
            ordered_inputs: true,
            hooks: FrontendCompilerHooks {
                lower_hir: runmat_hir::lower_selected_ordered_inputs,
                lower_mir: runmat_mir::lowering::lower_assembly_selected_ordered_inputs,
                compile_script: runmat_vm::compile_selected_ordered_inputs,
                compile_functions: compile_ordered_functions,
            },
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
