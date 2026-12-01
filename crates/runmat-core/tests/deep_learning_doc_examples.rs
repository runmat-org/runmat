#![cfg(not(target_arch = "wasm32"))]

//! The R2026a deep-learning doc examples that load classes from files on
//! the path (importTensorFlowNetwork writes and constructs its generated
//! custom layers), run through a session with its source loader. The other
//! doc examples run in runmat-vm/tests/deep_learning_builtins.rs; the
//! browser suite runs both lists.

use runmat_core::RunMatSession;
use runmat_gc::gc_test_context;

#[path = "../../runmat-vm/tests/support/deep_learning_doc_examples.rs"]
#[allow(dead_code)]
mod doc_examples;
#[path = "../../runmat-vm/tests/support/deep_learning_fixtures.rs"]
#[allow(dead_code)]
mod doc_fixtures;

#[test]
fn session_doc_examples_execute() {
    run(doc_examples::SESSION_DOC_EXAMPLES, false);
}

/// importTensorFlowNetwork example 3 (open: namespaced class identity).
#[test]
#[ignore]
fn session_doc_examples_open_execute() {
    run(doc_examples::SESSION_DOC_EXAMPLES_OPEN, true);
}

fn run(examples: &'static [(&'static str, &'static str)], generated_noise_layers: bool) {
    std::thread::Builder::new()
        .stack_size(256 * 1024 * 1024)
        .spawn(move || {
            gc_test_context(|| {
                let directory = tempfile::TempDir::new().expect("doc example folder");
                for (name, contents) in doc_fixtures::doc_example_files() {
                    std::fs::write(directory.path().join(name), contents).expect("fixture");
                }
                let folder = directory.path().to_string_lossy().replace('\'', "''");
                let mut session =
                    RunMatSession::with_options(false, false).expect("create session");
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("session test runtime");
                let _entered = runtime.enter();
                for (api, script) in examples {
                    let program =
                        format!("cd('{folder}');\n{script}\n{}", doc_examples::DISPLAY_CHECK);
                    let result =
                        runmat_core::execute_text_request_for_testing(&mut session, &program)
                            .unwrap_or_else(|error| panic!("{api} doc example: {error:?}"));
                    assert!(
                        result.error.is_none(),
                        "{api} doc example failed: {:?}",
                        result.error
                    );
                }
                // The generated layers are ordinary class files.
                let (namespace, count) = if generated_noise_layers {
                    ("+digitsDAGnetwithnoise", 3)
                } else {
                    ("+digitsDAGnet", 1)
                };
                let generated = std::fs::read_dir(directory.path().join(namespace))
                    .expect("generated namespace")
                    .count();
                assert_eq!(generated, count);
            })
        })
        .expect("spawn doc example thread")
        .join()
        .expect("doc example thread");
}
