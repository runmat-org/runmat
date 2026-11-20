use runmat_core::{
    build_tool::SelectedBuildFile, ExecutableSource, InvocationControl, ProcedureInvocation,
    ProcedureTarget, RunMatSession,
};
use runmat_parser::debugger::DebugStopLocation;
use runmat_value::Value;

const SOURCE: &str = r#"function handles = metadata_file()
handles = localfunctions();
    function z = nestedTask(x)
    z = x;
    end
end
function y = child_local(x)
y = x + 1;
end
function y = compileTaSk(context)
% Compile selected source.
% Other help lines are not task descriptions.
y = context + 2;
end
function y = packageTask(context)
y = context;
end
"#;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), tokio::test)]
async fn function_file_excludes_primary_from_localfunctions() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    let unit = session
        .compile_executable_unit(
            ExecutableSource::new("path:function-source-metadata", "metadata_file.m", SOURCE),
            None,
        )
        .await
        .expect("function file compiles");
    let build = SelectedBuildFile::from_executable(unit).expect("selected build declarations");
    let unit = build.executable();
    let mut invocation = ProcedureInvocation::function("metadata_file", Vec::new());
    invocation.requested_outputs = 1;
    let output = session
        .invoke_executable(unit, invocation, &InvocationControl::default())
        .await
        .expect("invoke primary function");
    let [Value::Cell(handles)] = output.as_slice() else {
        panic!("expected one local-functions cell result: {output:?}");
    };
    assert_eq!(handles.shape, vec![1, 3]);
    for name in ["child_local", "compileTaSk", "packageTask"] {
        assert!(handles.data().iter().any(
            |value| matches!(value, Value::BoundFunctionHandle(handle) if handle.name == name)
        ));
    }
    let task_origin = |name| {
        unit.debugger_function_origin(None, DebugStopLocation::LocalFunction(name))
            .unwrap()
            .unwrap()
    };
    let compile_task = build.task_declarations().first().expect("first task");
    assert_eq!(compile_task.name(), "compile");
    assert_eq!(compile_task.description(), Some("Compile selected source."));
    assert_eq!(compile_task.origin(), task_origin("compileTaSk"));
    let package_task = build.task_declarations().get(1).expect("second task");
    assert_eq!(package_task.name(), "package");
    assert_eq!(package_task.description(), None);
    assert_eq!(build.task_declarations().len(), 2);
    assert_eq!(
        build.local_task_declaration(compile_task.origin()).unwrap(),
        Some(compile_task)
    );
    assert_eq!(
        build
            .local_task_declaration(task_origin("child_local"))
            .unwrap(),
        None
    );
    assert!(build.local_task_declaration(build.primary()).is_err());
    assert!(build
        .local_task_declaration(runmat_execution::FunctionBindingOrigin {
            program: runmat_execution::Digest::sha256(b"different build-file revision"),
            function: compile_task.origin().function,
        })
        .is_err());

    // This is the ordinary exact compiler invocation seam, with a scalar
    // test input. A language-level TaskContext and runner are separate.
    let output = session
        .invoke_executable(
            unit,
            ProcedureInvocation {
                target: ProcedureTarget::SemanticFunction(compile_task.origin().function),
                arguments: vec![Value::Num(40.0)].into(),
                requested_outputs: 1,
            },
            &InvocationControl::default(),
        )
        .await
        .expect("invoke the exact selected compiler body");
    assert_eq!(output.as_slice(), &[Value::Num(42.0)]);
}
