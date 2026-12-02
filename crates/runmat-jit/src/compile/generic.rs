use std::collections::BTreeMap;

use cranelift_codegen::settings::Configurable;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{default_libcall_names, Linkage, Module};

use crate::{JitError, JitResult};

pub struct GenericCompiler;

/// Backend policy, separate from representation specialization/tier admission.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CompilerOptimization {
    /// Legacy entrypoints: cold generic code unoptimized, specialized code speed.
    #[default]
    TierDefault,
    None,
    Size,
    Speed,
}

impl CompilerOptimization {
    pub fn cranelift_opt_level(self, specialized: bool) -> &'static str {
        match self {
            Self::TierDefault if specialized => "speed",
            Self::TierDefault | Self::None => "none",
            Self::Size => "speed_and_size",
            Self::Speed => "speed",
        }
    }
}

impl GenericCompiler {
    pub fn compile(
        assembly: &runmat_native_codegen::NativeAssembly,
    ) -> JitResult<runmat_native_executor::NativeExecutable> {
        Self::compile_with_optimization(assembly, CompilerOptimization::TierDefault, false)
    }

    pub fn compile_specialized(
        assembly: &runmat_native_codegen::NativeAssembly,
    ) -> JitResult<runmat_native_executor::NativeExecutable> {
        Self::compile_with_optimization(assembly, CompilerOptimization::TierDefault, true)
    }

    pub fn compile_with_policy(
        assembly: &runmat_native_codegen::NativeAssembly,
        policy: CompilerOptimization,
    ) -> JitResult<runmat_native_executor::NativeExecutable> {
        Self::compile_with_optimization(assembly, policy, false)
    }

    fn compile_with_optimization(
        assembly: &runmat_native_codegen::NativeAssembly,
        policy: CompilerOptimization,
        specialized: bool,
    ) -> JitResult<runmat_native_executor::NativeExecutable> {
        assembly.verify()?;
        assembly.target.require_host_executable()?;
        let mut flags = cranelift_codegen::settings::builder();
        flags
            .set("use_colocated_libcalls", "false")
            .map_err(module_error)?;
        flags.set("is_pic", "false").map_err(module_error)?;
        flags.set("enable_verifier", "true").map_err(module_error)?;
        flags
            .set("opt_level", policy.cranelift_opt_level(specialized))
            .map_err(module_error)?;
        // This module and its host-tuned code remain in-process behind the
        // executor/cache owner; no portable machine-code cache key is claimed.
        let isa = runmat_native_codegen::cranelift::compilation_isa(
            &assembly.target,
            runmat_native_codegen::cranelift::IsaCompilationPurpose::ExactHostInProcessJit,
            cranelift_codegen::settings::Flags::new(flags),
        )?;
        let builder = JITBuilder::with_isa(isa, default_libcall_names());
        let mut module = JITModule::new(builder);
        let mut definitions = Vec::with_capacity(assembly.functions.len());
        let mut retained_code_bytes = 0_u64;
        for function in &assembly.functions {
            runmat_gc_api::safepoint_poll();
            let compiled =
                runmat_native_codegen::cranelift::lower_function(function, &assembly.target)?;
            let symbol = format!("runmat_native_f{}", function.id.0);
            let id = module
                .declare_function(&symbol, Linkage::Export, &compiled.ir.signature)
                .map_err(module_error)?;
            let mut context = module.make_context();
            context.func = compiled.ir;
            module
                .define_function(id, &mut context)
                .map_err(module_error)?;
            runmat_gc_api::safepoint_poll();
            let function_bytes = context
                .compiled_code()
                .map(|code| u64::from(code.code_info().total_size))
                .ok_or_else(|| JitError::Module("compiled function has no emitted code".into()))?;
            retained_code_bytes = retained_code_bytes
                .checked_add(function_bytes)
                .ok_or_else(|| JitError::Module("compiled code size exceeds u64".into()))?;
            definitions.push((function.id, id));
        }
        module.finalize_definitions().map_err(module_error)?;
        let entrypoints = definitions
            .into_iter()
            .map(|(function, id)| {
                let address = module.get_finalized_function(id);
                // SAFETY: every exported function is defined with Runtime's
                // NativeEntryPoint signature and the module remains retained.
                let entrypoint = unsafe {
                    std::mem::transmute::<*const u8, runmat_runtime::native::NativeEntryPoint>(
                        address,
                    )
                };
                (function, entrypoint)
            })
            .collect::<BTreeMap<_, _>>();
        runmat_native_executor::NativeExecutable::owned(entrypoints, retained_code_bytes, module)
            .map_err(JitError::from)
    }
}

fn module_error(error: impl std::fmt::Display) -> JitError {
    JitError::Module(error.to_string())
}
