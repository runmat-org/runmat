//! MATLAB scope of indirect calls and evaluated expressions.
#![cfg(not(target_arch = "wasm32"))]

use runmat_core::RunMatSession;
use runmat_gc::gc_test_context;
use runmat_parser::CompatMode;

fn run(session: &mut RunMatSession, code: &str) {
    let request = runmat_core::abi::ExecutionRequest::for_source(
        runmat_core::abi::SourceInput::Text {
            name: "<feval-local-scope>".into(),
            text: code.to_string(),
        },
        CompatMode::Matlab,
        runmat_core::abi::HostExecutionPolicy::default(),
        session.workspace_handle(),
    );
    let outcome = futures::executor::block_on(session.execute_request(request))
        .result
        .expect("execution");
    assert!(!outcome.has_errors(), "{code}: {:?}", outcome.diagnostics);
}

#[test]
fn feval_by_name_reaches_a_local_function_only_inside_its_file() {
    gc_test_context(|| {
        let _filesystem = runmat_filesystem::provider_override_lock();
        let directory = tempfile::tempdir().expect("function folder");
        // Inside libfn.m, feval resolves the local function helper by char
        // and by string name, with no handle.
        std::fs::write(
            directory.path().join("libfn.m"),
            "function y = libfn(x)\n    y = feval('helper', x) + feval(\"helper\", x);\nend\nfunction y = helper(x)\n    y = x + 1;\nend\n",
        )
        .expect("write libfn.m");
        let folder = directory.path().to_string_lossy().replace('\'', "''");
        let mut session = RunMatSession::with_options(false, false).expect("session");
        // Outside libfn.m the local name does not resolve: MATLAB reports an
        // undefined function.
        run(
            &mut session,
            &format!(
                "addpath('{folder}');\ninside = libfn(2);\noutside = '';\ntry\n    feval('helper', 2);\ncatch err\n    outside = err.identifier;\nend\n"
            ),
        );
        let variables = session.get_variables().expect("workspace");
        assert_eq!(
            variables.get("inside"),
            Some(&runmat_value::Value::Num(6.0))
        );
        let outside = match variables.get("outside") {
            Some(runmat_value::Value::CharArray(chars)) => chars.row_string(),
            other => panic!("outside identifier: {other:?}"),
        };
        assert!(
            outside
                .as_deref()
                .is_some_and(|id| id.ends_with(":UndefinedFunction")),
            "{outside:?}"
        );
    });
}

#[test]
fn nested_replacement_expression_reads_the_callers_workspace() {
    gc_test_context(|| {
        let _filesystem = runmat_filesystem::provider_override_lock();
        let mut session = RunMatSession::with_options(false, false).expect("session");
        run(
            &mut session,
            r#"
        items.labels = {'one','two'};
        labels = regexprep('2 1','([0-9]+)','${items.labels{str2double($1)}}');
        assert(strcmp(labels,'two one'));
        "#,
        );
    });
}
