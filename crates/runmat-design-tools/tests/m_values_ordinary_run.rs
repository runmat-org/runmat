//! A function gives a design the answer that it gives an ordinary run in the project. This test
//! selects the program's files, so it has a program of its own.
#![cfg(all(feature = "m-values", not(target_arch = "wasm32")))]

use runmat_cad::value::m_functions::MRunner;
use runmat_core::abi::{ExecutionRequest, HostExecutionPolicy, SourceInput};
use runmat_design_tools::inspect::m_values::SessionRunner;
use runmat_filesystem::SandboxFsProvider;
use std::{path::PathBuf, sync::Arc};

/// The answer of `tableSum()` in an ordinary session over the project.
fn ordinary_run() -> Result<f64, String> {
    let mut session = runmat_core::RunMatSession::with_options(false, false).unwrap();
    let request = ExecutionRequest::for_source(
        SourceInput::Text {
            name: "<person>".into(),
            text: "addpath('/parts'); v = tableSum(); v + 0".into(),
        },
        session.compat_mode(),
        HostExecutionPolicy::default(),
        session.workspace_handle(),
    );
    let answer = futures::executor::block_on(session.execute_request(request))
        .result
        .map_err(|error| error.to_string())?;
    if let Some(error) = answer.value().diagnostics.first() {
        return Err(error.message.clone());
    }
    match answer.value().flow.durable_workspace_value() {
        Some(runmat_value::Value::Num(value)) => Ok(*value),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_function_in_a_subfolder_answers_as_in_an_ordinary_run() {
    let project = std::env::temp_dir()
        .canonicalize()
        .unwrap()
        .join(format!("runmat-ordinary-run-{}", std::process::id()));
    let text = "function v = tableSum()\nv = sum(readmatrix('tables/data.csv'), 'all');\nend\n";
    let write = |name: &str, text: &str| {
        let path = project.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    };
    write("parts/tableSum.m", text);
    // The project's own table and one beside the function: a path starts at the project's folder.
    write("tables/data.csv", "3,4\n");
    write("parts/tables/data.csv", "100,200\n");

    let files = || Arc::new(SandboxFsProvider::new(project.clone()).unwrap());
    let _files = runmat_filesystem::replace_provider(files());
    let design = || {
        SessionRunner::for_project(files(), PathBuf::from("/")).call(
            &[("/parts/tableSum.m".into(), text.into())],
            "tableSum",
            &[],
        )
    };
    assert_eq!(ordinary_run(), Ok(7.0));
    assert_eq!(design(), Ok(vec![7.0]));

    std::fs::remove_file(project.join("tables/data.csv")).unwrap();
    let ordinary = ordinary_run().unwrap_err();
    assert!(ordinary.contains("tables/data.csv"), "{ordinary}");
    let error = design().unwrap_err();
    assert!(error.starts_with("/parts/tableSum.m:2: "), "{error}");
    assert!(error.contains("tables/data.csv"), "{error}");
    std::fs::remove_dir_all(project).unwrap();
}
