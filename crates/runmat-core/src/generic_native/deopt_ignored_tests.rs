//! A native frame with ignored `~` inputs deoptimizes into the VM by MIR
//! local: the resumed frame keeps the original `nargin`, binds only the named
//! input, and lists neither the ignored positions nor the implicit counts.

use super::*;
use futures::executor::block_on;
use runmat_native_executor::deopt::{DeoptimizationPolicy, FaultInjection, ResumeTarget};
use runmat_native_executor::execute::NativeInvocationStep;
use runmat_value::Tensor;

const SOURCE: &str = "function r = nativeIgnoredDeopt(~, x, ~)\nglobal ignoredPasses\nignoredPasses = ignoredPasses + 1;\nprobe = sqrt(x);\nnames = who;\nextra = sum(~strcmp(names,'x') & ~strcmp(names,'probe') & ~strcmp(names,'ignoredPasses'));\nr = [x, nargin, nargout, numel(names), extra, probe, ignoredPasses];\nend\n";

#[test]
fn ignored_input_frame_deoptimizes_into_the_vm_by_mir_local() {
    runmat_gc::gc_test_context(|| {
        let mut session = crate::RunMatSession::with_options(false, false).expect("session init");
        session.configure_runtime_context();
        let seeded = crate::execute_text_request_for_testing(
            &mut session,
            "global ignoredPasses; ignoredPasses = 0;",
        )
        .expect("initialize global pass count");
        assert!(seeded.error.is_none(), "{:?}", seeded.error);
        let unit = block_on(session.compile_executable_unit(
            crate::ExecutableSource::new("native-ignored-deopt@1", "nativeIgnoredDeopt.m", SOURCE),
            None,
        ))
        .expect("compile ignored-input deoptimization fixture");
        let compiled = super::super::compile::compile(&unit, Some("nativeIgnoredDeopt"))
            .expect("compile native fixture");
        let assembly = unit
            .prepare_native_compilation_for(Some("nativeIgnoredDeopt"))
            .expect("prepare the same native product")
            .lower(runmat_native_codegen::NativeTarget::current())
            .expect("lower the same native product");
        let sqrt_start = u64::try_from(SOURCE.find("sqrt(").expect("fixture sqrt call"))
            .expect("source offset fits portable span");
        let sqrt_sites = assembly
            .functions
            .iter()
            .find(|function| function.id == compiled.entrypoint)
            .expect("selected native function")
            .blocks
            .iter()
            .flat_map(|block| block.instructions.iter())
            .filter(|instruction| {
                instruction.source.span.start <= sqrt_start
                    && sqrt_start < instruction.source.span.end
            })
            .filter_map(|instruction| instruction.safepoint)
            .collect::<Vec<_>>();
        let [safepoint] = sqrt_sites.as_slice() else {
            panic!("the sqrt source must have one native safepoint: {sqrt_sites:?}");
        };
        let runtime = unit
            .bind_runtime_sources(session.runtime_context().clone())
            .expect("bind exact native product sources for this invocation")
            .with_program_revision(Some(unit.revision().program_revision.clone()));
        let arguments = runmat_runtime::call::RootedFunctionArguments::ordinary(
            runmat_runtime::execution::RootedValues::new(vec![
                Value::string("discarded"),
                Value::Num(81.0),
                Value::Num(-1.0),
            ])
            .expect("root the caller arguments"),
        );
        let mut invocation = block_on(
            compiled.executor.begin_rooted_request_async(
                runmat_native_executor::RootedNativeInvocationRequest {
                    function: compiled.entrypoint,
                    arguments,
                    requested_outputs: 1,
                    runtime: runtime.clone(),
                    lexical_environment: None,
                    deoptimization: DeoptimizationPolicy {
                        target: ResumeTarget::Interpreter,
                        ..DeoptimizationPolicy::default()
                    }
                    .inject(FaultInjection::Safepoint(*safepoint)),
                    osr_target: None,
                    workspace: None,
                },
            ),
        )
        .expect("an ordered native frame admits interpreter deoptimization");
        let execution = block_on(async {
            loop {
                match invocation.advance().expect("advance native product") {
                    NativeInvocationStep::Completed(_) => {
                        panic!("selected safepoint must physically deoptimize")
                    }
                    NativeInvocationStep::Suspended {
                        continuation,
                        generation,
                    } => invocation
                        .resume_suspension(continuation, generation)
                        .await
                        .expect("resume exact native suspension"),
                    NativeInvocationStep::Deoptimized { target, frame, .. } => {
                        assert_eq!(
                            target,
                            runmat_runtime::native::NativeResumeKind::INTERPRETER
                        );
                        assert_eq!(frame.supplied_inputs, 3, "original caller positions");
                        let environment = invocation
                            .deoptimized_lexical_environment()
                            .expect("retain exact deoptimized activation");
                        break super::resume_interpreter(
                            &unit,
                            frame,
                            1,
                            runtime.clone(),
                            environment,
                            None,
                        )
                        .await
                        .expect("resume the ordered frame in the VM");
                    }
                }
            }
        });
        // x, nargin, nargout, who count, unexpected names, probe, passes.
        let expected = Tensor::new(vec![81.0, 3.0, 1.0, 3.0, 0.0, 9.0, 1.0], vec![1, 7]).unwrap();
        assert_eq!(execution.outputs.as_slice(), &[Value::Tensor(expected)]);
    });
}
