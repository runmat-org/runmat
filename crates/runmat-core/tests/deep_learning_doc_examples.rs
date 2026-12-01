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

/// A package class constructed through feval and through a direct call has
/// the package-qualified class identity, with an implicit and with an
/// explicit constructor, including both entry points for one class in one
/// session.
#[test]
fn package_class_identity_is_qualified() {
    let scripts = [
        ("feval", "a = feval('pkg.Thing');\nassert(strcmp(class(a), 'pkg.Thing') && a.Value == 3);\n"),
        ("direct", "b = pkg.Thing();\nassert(strcmp(class(b), 'pkg.Thing') && b.Value == 3);\n"),
        (
            "feval then direct",
            "a = feval('pkg.Thing');\nb = pkg.Thing();\nc = feval('pkg.Thing');\nassert(strcmp(class(a), 'pkg.Thing') && strcmp(class(b), 'pkg.Thing') && strcmp(class(c), 'pkg.Thing') && b.Value == 3);\n",
        ),
        (
            "explicit constructor",
            "a = feval('pkg.Made', 5);\nb = pkg.Made(6);\nassert(strcmp(class(a), 'pkg.Made') && strcmp(class(b), 'pkg.Made') && a.Value == 5 && b.Value == 6);\n",
        ),
    ];
    let mut failures = Vec::new();
    for (label, script) in scripts {
        if let Err(message) = run_in_package_folder(script) {
            failures.push(format!("{label}: {message}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Builtins calling methods of user classes through a session, with the
/// classes inline in the script and as class files on the current folder
/// (the browser loads classes the second way): minibatchqueue and readall
/// over custom datastores, feval/arrayfun/cellfun over a user method.
#[test]
fn builtins_call_user_class_methods_in_a_session() {
    let scripts = [
        (
            "subsettable datastore",
            doc_examples::MINIBATCHQUEUE_READS_A_SUBSETTABLE_CUSTOM_DATASTORE,
        ),
        (
            "lazy minibatchqueue",
            doc_examples::MINIBATCHQUEUE_READS_CUSTOM_DATASTORES_LAZILY,
        ),
        (
            "feval/arrayfun/cellfun",
            doc_examples::BUILTINS_CALL_USER_CLASS_METHODS,
        ),
    ];
    let mut failures = Vec::new();
    for (label, script) in scripts {
        for class_files in [false, true] {
            if let Err(message) = run_class_script(script, class_files) {
                failures.push(format!("{label} (class files: {class_files}): {message}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

fn run_class_script(script: &'static str, class_files: bool) -> Result<(), String> {
    std::thread::Builder::new()
        .stack_size(256 * 1024 * 1024)
        .spawn(move || {
            let _folder = CURRENT_FOLDER.lock().unwrap_or_else(|e| e.into_inner());
            std::env::set_current_dir(std::env::temp_dir()).expect("leave the removed folder");
            gc_test_context(|| {
                let directory = tempfile::TempDir::new().expect("folder");
                let mut parts = script.split("\nclassdef ");
                let statements = parts.next().expect("statements");
                let body = if class_files {
                    for class in parts {
                        let name = class
                            .split(|c: char| !c.is_alphanumeric() && c != '_')
                            .next()
                            .expect("class name");
                        std::fs::write(
                            directory.path().join(format!("{name}.m")),
                            format!("classdef {class}"),
                        )
                        .expect("class file");
                    }
                    statements.to_string()
                } else {
                    script.to_string()
                };
                let folder = directory.path().to_string_lossy().replace('\'', "''");
                let mut session =
                    RunMatSession::with_options(false, false).expect("create session");
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("session test runtime");
                let _entered = runtime.enter();
                let program = format!("cd('{folder}');\n{body}");
                match runmat_core::execute_text_request_for_testing(&mut session, &program) {
                    Err(error) => Err(format!("{error:?}")),
                    Ok(result) => match &result.error {
                        Some(error) => Err(format!("{error:?}")),
                        None => Ok(()),
                    },
                }
            })
        })
        .expect("spawn")
        .join()
        .unwrap_or_else(|_| Err("thread panicked".into()))
}

static CURRENT_FOLDER: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn run_in_package_folder(script: &'static str) -> Result<(), String> {
    std::thread::Builder::new()
        .stack_size(256 * 1024 * 1024)
        .spawn(move || {
            let _folder = CURRENT_FOLDER.lock().unwrap_or_else(|e| e.into_inner());
            // The previous test's folder is gone; leave it before creating a session.
            std::env::set_current_dir(std::env::temp_dir()).expect("leave the removed folder");
            gc_test_context(|| {
                let directory = tempfile::TempDir::new().expect("folder");
                let package = directory.path().join("+pkg");
                std::fs::create_dir_all(&package).expect("package folder");
                std::fs::write(
                    package.join("Thing.m"),
                    "classdef Thing\n  properties\n    Value = 3;\n  end\nend\n",
                )
                .expect("class file");
                std::fs::write(
                    package.join("Made.m"),
                    "classdef Made\n  properties\n    Value\n  end\n  methods\n    function obj = Made(v)\n      obj.Value = v;\n    end\n  end\nend\n",
                )
                .expect("class file");
                let folder = directory.path().to_string_lossy().replace('\'', "''");
                let mut session =
                    RunMatSession::with_options(false, false).expect("create session");
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("session test runtime");
                let _entered = runtime.enter();
                let program = format!("cd('{folder}');\n{script}");
                match runmat_core::execute_text_request_for_testing(&mut session, &program) {
                    Err(error) => Err(format!("{error:?}")),
                    Ok(result) => match &result.error {
                        Some(error) => Err(format!("{error:?}")),
                        None => Ok(()),
                    },
                }
            })
        })
        .expect("spawn")
        .join()
        .unwrap_or_else(|_| Err("thread panicked".into()))
}

/// importTensorFlowNetwork example 3.
#[test]
fn session_doc_examples_noise_execute() {
    run(doc_examples::SESSION_DOC_EXAMPLES_NOISE, true);
}

fn run(examples: &'static [(&'static str, &'static str)], generated_noise_layers: bool) {
    std::thread::Builder::new()
        .stack_size(256 * 1024 * 1024)
        .spawn(move || {
            let _folder = CURRENT_FOLDER.lock().unwrap_or_else(|e| e.into_inner());
            // The previous test's folder is gone; leave it before creating a session.
            std::env::set_current_dir(std::env::temp_dir()).expect("leave the removed folder");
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
