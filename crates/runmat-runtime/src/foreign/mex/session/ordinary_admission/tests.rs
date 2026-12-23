use super::*;
use crate::context::RuntimeContextGuard;
use crate::source_context::bind_portable_source_map_v2;
use runmat_execution::{ExecutableSourceMapV2, ExecutableSourceRecordV2};
use runmat_types::ProgramSourceId;
use runmat_value::Value;

#[test]
fn segmented_stack_can_probe_for_mex_but_cannot_admit_a_selected_file() {
    let Some(suffix) = runmat_mex::mex_suffix() else {
        return;
    };
    let _provider_lock = runmat_filesystem::provider_override_lock();
    let directory = tempfile::tempdir().expect("temporary module directory");
    let module = directory
        .path()
        .join(format!("test_stack_admission.{suffix}"));
    let name = module.to_str().expect("module path is UTF-8");
    let text = "value = 1;";
    let sources = ExecutableSourceMapV2::new(vec![ExecutableSourceRecordV2 {
        source_id: ProgramSourceId(0),
        owner_identity: "stack-admission-test".into(),
        relative_path: "entry.m".into(),
        content_revision: Digest::sha256(text.as_bytes()),
        display_name: "entry.m".into(),
        text: text.into(),
    }])
    .expect("portable source map");
    let runtime = bind_portable_source_map_v2(
        RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new())),
        &sources,
    )
    .expect("bind selected source");
    let owner = SelectedProgramSourceOwner::capture(&runtime, &sources)
        .expect("capture exact source authority");
    let _scope = RuntimeContextGuard::enter(runtime.clone());
    let _stack = runtime.enter_execution_stack(RuntimeExecutionStack::Segmented);
    let session = Rc::new(MexRuntimeSession::new());
    let call = |arguments| {
        futures::executor::block_on(session.load_ordinary_admitted_and_call(
            name,
            arguments,
            0,
            runtime.clone(),
            &owner,
        ))
    };
    let arguments = crate::call::RootedFunctionArguments::ordinary(
        crate::execution::RootedValues::new(vec![Value::Num(7.0)]).expect("root arguments"),
    );
    let ControlFlow::Continue(arguments) = call(arguments) else {
        panic!("missing MEX must preserve arguments for semantic dispatch");
    };
    assert!(matches!(arguments.supplied(), [Value::Num(7.0)]));

    std::fs::write(&module, b"must not reach the native loader").expect("create selected file");
    let ControlFlow::Break(Err(error)) = call(arguments) else {
        panic!("selected MEX must reject invocation on the segmented stack");
    };
    assert_eq!(
        error.identifier(),
        Some("RunMat:Foreign:ExecutionStackViolation")
    );
}
